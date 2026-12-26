# Offload (`Oflo`) Containerized Distributed Training Cluster (`oflo-train`)

Hardware-agnostic, NAT-safe distributed fine-tuning engine for **Offload (`Oflo`)**. Runs isolated compute containers (NVIDIA CUDA, AMD ROCm, CPU) or native Apple Silicon MPS workers orchestrated directly by `Oflo.exe`, `oflo-mcp`, `oflo-node`, `offload train`, or the thin standalone launchers in `scripts/`.

---

## Architecture Highlights

- **Pure-Rust Host Orchestration + Isolated PyTorch Compute Containers:** `oflo-core` handles cross-OS hardware discovery, physical NIC ranking, multi-PC inference drain/restore, firewall diagnostics, and live `Oflo.exe` telemetry, while `oflo-train` executes vendor-optimized PyTorch kernels inside a clean reproducible container boundary.
- **Zero `.wslconfig` Edits & Fixed NAT-Safe Ports:** Works out of the box on Windows 10, Windows 11, Linux, and macOS over **Direct Ethernet**, **Router LAN**, and **Wi-Fi**:
  - `29500/tcp` — Control plane (HMAC auth, 6-stage fail-loud preflight, 3-pass calibration RPC, barriers, FP64 scalar allreduce, optional read-only HF artifact mirror).
  - `29510/tcp` — Full-duplex binary tensor plane (`OFT1` 40-byte header + CRC32C + 8 MiB chunking + `step_id` fencing + pairwise-negotiated FP8/INT8+zstd codecs + bounded Wi-Fi `ECONNRESET` replay ring).
  - `29520/tcp` — Live HTTP/SSE telemetry API (`/health`, `/api/v1/plan`, `/api/v1/status`, `/api/v1/events`, embedded monitor `/`, Bearer `POST /api/v1/stop`).
  - **Outbound-only Workers on `N=2` and DiLoCo:** Workers initiate outbound connections to Coordinator `:29500`/`:29510` with **zero inbound firewall rules** required on the Worker machine.
- **Topologies & Hardware Saturation:**
  - **Solo** (single GPU or multi-GPU single PC)
  - **Asymmetric 1F1B Pipeline Parallelism** (`M >= 4 * P`, zero CPU layer swap, 512-token chunked cross-entropy, per-stage gradient checkpointing, explicit GRPO KV-cache budgeting)
  - **Equal-`H_sync` Throughput-Weighted DiLoCo** (throughput-proportional effective batch `B_i = m_i * ga_i`, local error-feedback residual `e_i`, FP32 outer Nesterov merge)
  - **3-Pass Empirical Hardware Calibrator** drives discrete GPUs to `82%–91%` safe free VRAM (`70%–78%` unified RAM on Apple Silicon) with recoverable OOM step-down and step-up.
- **Fail-Loud Guarantee:** Never silently drops failed remote GPUs to solo CPU-offload unless `--allow-degraded` is explicitly requested. Every preflight/runtime error surfaces immediately in `clusterError`.

---

## Supported Hardware Stacks (Homogeneous & Mixed-Vendor Clusters)

| Backend | Container / Runtime | Telemetry | Precision & Quantization | Inter-Node Codec (Auto-Negotiated) |
| :--- | :--- | :--- | :--- | :--- |
| **NVIDIA CUDA** (`sm_75`–`sm_120+`) | `docker/Dockerfile.cuda` (`--gpus all`) | `pynvml` (VRAM, util, temp, blocking PIDs) | `sm_75`: FP16 + NF4; `sm_80+`: BF16 + NF4; `sm_89+`: BF16 + NF4 + native FP8 | `fp8_e4m3`/`fp8_e5m2` (`sm_89+`), `int8_block` (mixed/`sm_75–86`), `bf16_raw` (>=1.8 Gbps) |
| **AMD ROCm** (RDNA 2/3/4, CDNA) | `docker/Dockerfile.rocm` (`/dev/kfd`, `/dev/dri`) | `amdsmi` / `rocm-smi` | BF16 / FP16 + ROCm QLoRA/LoRA | `bf16_raw`, `fp16_raw`, `int8_block` + `zstd` |
| **Intel XPU** (Arc / Data Center) | `docker/Dockerfile.cpu` or native (`torch.xpu`) | `torch.xpu` + sysfs | BF16 / FP16 LoRA | `bf16_raw`, `int8_block` + `zstd` |
| **Apple Silicon MPS** (M1–M4) | Native macOS Python (`scripts/oflo-train.sh`) | `torch.mps` + `vm_stat` | FP16 / BF16 (M3+) LoRA (`70%–78%` unified RAM) | `fp16_raw`, `int8_block` + `zstd` |
| **CPU / CI Fallback** (x86_64, arm64) | `docker/Dockerfile.cpu` or native | `psutil` | BF16 / FP32 LoRA (`75%` free RAM) | `int8_block` + `zstd`, `fp32_raw` |

Mixed-vendor clusters (e.g., Windows 11 NVIDIA RTX + Linux AMD ROCm + macOS Apple Silicon) automatically negotiate compatible precision and `int8_block` / `zstd` wire codecs over fixed TCP ports.

---

## Supported Free Training Systems

All built-in `Oflo` workloads and pluggable free open-source frameworks run across your cluster and export canonical 1-GPU-equivalent PEFT adapters plus Ollama `0.40.22+` GGUF models (`FROM <merged.gguf>` with `-llama-router` guard):

| Category | Systems | Topologies |
| :--- | :--- | :--- |
| **Built-in `Oflo` Workloads** | `SFT (rsLoRA)`, `Preference (DPO)` (zero-VRAM `disable_adapters()` + SQLite ref cache), `RL (GRPO)` (pipelined stage-local KV decode + sandboxed verifiable rewards + Schulman k3 KL) | `solo`, `pipeline_1f1b`, `weighted_diloco` |
| **Pluggable Open-Source `TrainerBackend`** | `native` (PyTorch/HF PEFT), `trl` (HF TRL), `unsloth` (optional fast kernels on CUDA/ROCm), `llama_factory`, `axolotl`, `torchtune` (standard `adapter_model.safetensors` delta sync) | `solo`, `weighted_diloco` (plus `pipeline_1f1b` for `native`) |

---

## Building Container Images

Run from inside `training-cluster/`:

```bash
# NVIDIA CUDA 12.8 (Turing through Blackwell)
docker build -f docker/Dockerfile.cuda -t oflo-train:cuda .

# AMD ROCm 6.3+ (RDNA 2/3/4 & CDNA)
docker build -f docker/Dockerfile.rocm -t oflo-train:rocm .

# Lightweight CPU / CI image
docker build -f docker/Dockerfile.cpu -t oflo-train:cpu .
```

All three images bake `tini`, expose `29500`, `29510`, `29520`, set `ENTRYPOINT ["/usr/bin/tini", "--", "oflo-train"]`, and stamp a deterministic source-tree SHA-256 digest into `/etc/oflo-train-image-digest` so mixed-vendor nodes built from the same commit pass preflight parity while code/schema drift fails loudly.

For offline/airgapped builds where downloading `convert_hf_to_gguf.py` is unwanted, pass `--build-arg INSTALL_GGUF_CONVERTER=0`.

---

## Cross-OS Onboarding & Launchers

### 0. Native `Oflo` Integration (Recommended)

Use `Oflo.exe` (**Training** / **Cluster Settings** panels) or the `offload` CLI — `oflo-core` drains inference on all paired PCs, checks firewalls, launches containers, and streams live telemetry automatically:

```bash
offload train doctor
offload train up --model Qwen/Qwen2.5-7B-Instruct --workload sft --trainer-backend native --expected-nodes 2
offload train status
offload train stop
```

### 1. Windows 10 & Windows 11 (`scripts/oflo-train.ps1` — PowerShell 5.1+)

No `.wslconfig` edits or mirrored networking required.

1. **One-time Firewall Setup on the Coordinator PC (elevated Administrator PowerShell):**
   Direct-Ethernet links (`169.254.x.x` / `192.168.137.x`) commonly classify as Windows **Public** profile. `--setup-firewall` opens TCP `29500`, `29510`, `29520` on **both Private and Public** profiles restricted strictly to private/link-local subnets:
   ```powershell
   .\scripts\oflo-train.ps1 --setup-firewall
   ```
2. **Inspect Ranked Physical NICs & Hardware:**
   Physical NICs are automatically ranked `direct_ethernet > lan_ethernet > wifi` while stripping `vEthernet`, `WSL`, `Docker`, `Hyper-V`, `Tailscale`, and `ZeroTier`:
   ```powershell
   .\scripts\oflo-train.ps1 doctor
   .\scripts\oflo-train.ps1 --list-nics
   ```
3. **Start Coordinator (`--oflo-bridge` drains Ollama/Oflo pre-run and restores in `finally`):**
   ```powershell
   .\scripts\oflo-train.ps1 up `
     --model Qwen/Qwen2.5-14B-Instruct `
     --workload sft `
     --parallelism auto `
     --expected-nodes 2 `
     --oflo-bridge
   ```
   A 256-bit token is generated in `oflo-train-output\cluster.token` and passed via a restricted-ACL `--env-file` (never raw CLI argv).
4. **Join from a Windows Worker PC (outbound-only on `N=2` — zero inbound firewall rules needed):**
   ```powershell
   .\scripts\oflo-train.ps1 join `
     --coordinator 192.168.137.1:29500 `
     --token-file .\cluster.token `
     --expected-nodes 2 `
     --oflo-bridge
   ```

### 2. Linux (`scripts/oflo-train.sh` — NVIDIA CUDA, AMD ROCm, CPU)

Linux defaults to `--network host` (enabling zero-overhead networking and optional 4-point-gated NCCL/RCCL on homogeneous Ethernet). Add `--bridge-nat` to force isolated bridge NAT with fixed published ports.

```bash
# Optional firewall setup (ufw / firewalld, private subnets only)
sudo ./scripts/oflo-train.sh --setup-firewall

# Inspect detected GPU vendor (cuda/rocm/cpu) and ranked NICs
./scripts/oflo-train.sh doctor

# Coordinator
./scripts/oflo-train.sh up \
  --model Qwen/Qwen2.5-14B-Instruct \
  --workload grpo \
  --expected-nodes 2 \
  --oflo-bridge

# Worker (Linux CUDA, ROCm, or CPU; add --bridge-nat to test NAT mode)
./scripts/oflo-train.sh join \
  --coordinator 192.168.1.50:29500 \
  --token-file ./cluster.token \
  --expected-nodes 2 \
  --oflo-bridge
```

### 3. macOS Apple Silicon (`scripts/oflo-train.sh` — Native MPS)

Docker Desktop on macOS cannot pass Apple Metal MPS into Linux containers, so `scripts/oflo-train.sh` automatically selects `--native` mode on `Darwin/arm64` using the identical `oflo-train` wire protocol and control plane:

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[mps,gguf]"

# Join a Windows/Linux CUDA or ROCm Coordinator over Ethernet, LAN, or Wi-Fi
./scripts/oflo-train.sh join \
  --coordinator 192.168.1.50:29500 \
  --token-file ./cluster.token \
  --expected-nodes 2
```

---

## Network Topologies (Direct Ethernet, Router LAN, Wi-Fi)

| Link Class | Auto-Rank | Detection Heuristic | Recommended Topology |
| :--- | :---: | :--- | :--- |
| **`direct_ethernet`** | 1 (highest) | Wired Ethernet with `169.254.0.0/16`, `192.168.137.0/24`, or point-to-point static IP (no default gateway) | `pipeline_1f1b` (pooled VRAM) or `weighted_diloco` |
| **`lan_ethernet`** | 2 | Wired Ethernet with router default gateway | `pipeline_1f1b` or `weighted_diloco` |
| **`wifi`** | 3 | 802.11 / Wi-Fi / WLAN adapter | `weighted_diloco` (low sync overhead; automatic TCP reset replay ring) |

Override automatic selection on any OS with `--advertise-ip <LAN_IP>`.

---

## Dual-Bridge NAT + `LinkShaper` Verification

`docker-compose.yml` isolates `coord` (`coord_net`, `172.30.10.0/24`) and `worker` (`worker_net`, `172.30.20.0/24`) so they have **zero direct L3 reachability**, routing traffic strictly over fixed ports `29500` and `29510` through the pure-Python `asyncio` `tests/e2e/link_shaper.py` proxy (zero `CAP_NET_ADMIN` required):

```bash
# Export a 256-bit token (never passed as a CLI flag)
export OFLO_CLUSTER_TOKEN="$(openssl rand -hex 32)"

# Test over simulated Wi-Fi (15 ms +- 5 ms RTT, 200 Mbps cap)
OFLO_LINK_PRESET=WIFI OFLO_BACKEND=cpu docker compose up --build --abort-on-container-exit

# Available presets: DIRECT_ETHERNET (0.3ms / 2500Mbps), ROUTER_LAN (1ms / 1000Mbps), WIFI (15ms+-5ms / 200Mbps)
# Trigger mid-run TCP RST fault injection against active sessions via the LinkShaper control API:
curl -X POST http://127.0.0.1:29599/reset
```

Run `LinkShaper` directly in Python or CLI:

```bash
python3 tests/e2e/link_shaper.py \
  --forward 127.0.0.1:39500=127.0.0.1:29500 \
  --forward 127.0.0.1:39510=127.0.0.1:29510 \
  --preset WIFI \
  --inject-reset-after-sec 10
```

---

## Local Development & Tests

```bash
pip install -e ".[dev,ml,gguf]"
pytest tests/unit -v
pytest tests/e2e -v
```

### Troubleshooting Fail-Loud Preflight Errors

- **`clusterError: blocking VRAM process`**: Another app (e.g. `ollama`, `llama-server`, `rpc-server`) is holding GPU VRAM above the safe floor. Re-run with `--oflo-bridge` or free the named PID reported in the error.
- **`clusterError: TCP :29510 unreachable` on Windows**: Direct-Ethernet adapters default to Windows **Public** firewall profile. Run `.\scripts\oflo-train.ps1 --setup-firewall` in an Administrator PowerShell prompt on the Coordinator.
- **`clusterError: container_image_digest mismatch`**: Rebuild all nodes from the same `training-cluster/` commit (or pass identical `--build-arg OFLO_IMAGE_DIGEST=...`).
- **`clusterError: expected_nodes not met`**: A paired Worker did not join before timeout. Fix the Worker network/token or pass `--allow-degraded` explicitly if solo fallback is desired.
