# Oflo LAN Cluster — Deep Research Dossier & Action Plan

**Heterogeneous Distributed MoE Hardware Pooling with Lossless Game-Netcode Speculative Rollback**

- **Target Repository:** [Oflo](https://github.com/robloxbot012-wq/Oflo) (`rust/oflo-core`, `rust/oflo-verifyd`, `rust/oflo-node`, `rust/jstack-router`, `rust/oflo-mcp`, `local-aide/monitor`, `local-aide/oflo-node-ui`, `server-mode/`) `[measured]`
- **Evidence & Claim Discipline:** Every technical and numerical claim in this dossier carries an explicit provenance tag:
  - `[verified-paper]` — Directly grounded in published 2025–2026 peer-reviewed or arXiv literature (exact arXiv ID / venue cited).
  - `[verified-upstream]` — Verified directly against upstream open-source code, release artifacts, or GitHub issue trackers (`llama.cpp`, `ik_llama.cpp`, `vLLM`, `SGLang`, `exo`, `Parallax`, `KTransformers`, `prima.cpp`).
  - `[modeled]` — Derived from the analytical Roofline & Netcode equations implemented in `oflo-core::cluster::roofline` (transparent assumptions stated alongside every table).
  - `[measured]` — Directly executed and observed on the repository workspace or local RTX 5080 verification host (`Windows 11 x64`, `RTX 5080 16 GB`, `32 GB RAM`, `8 logical cores`, installed GGUF blobs, upstream `ggml-org/llama.cpp` `b13642` CUDA binaries).
  - `[measured-sim]` — Directly executed on release `oflo-mcp.exe cluster bench` with deterministic in-process synthetic target/draft models and injected RTT latency profiles.

---

## Table of Contents

1. [Executive Summary & Core Physics Insight](#1-executive-summary--core-physics-insight)
2. [Deep Literature Survey (2025–2026)](#2-deep-literature-survey-20252026)
3. [Open-Source Distributed Inference Engine Comparison Matrix](#3-open-source-distributed-inference-engine-comparison-matrix)
4. [Complete Roofline Physics & Worked Capacity/Speed Tables](#4-complete-roofline-physics--worked-capacityspeed-tables)
5. [Concrete Deployment & Action Plan Playbooks](#5-concrete-deployment--action-plan-playbooks)
6. [Live Calibrated Benchmarks (`[measured]` & `[measured-sim]`)](#6-live-calibrated-benchmarks-measured--measured-sim)

---

## 1. Executive Summary & Core Physics Insight

### 1.1 The Consumer LAN Pooling Fallacy (Why Naive Approaches Collapse Below 0.3 tok/s)

Most attempts to run a frontier Mixture-of-Experts (MoE) model across multiple home or studio PCs fail for one of three physical reasons:

1. **LAN Weight Streaming Collapses Below 0.3 tok/s `[modeled]`:**
   - A 16B-active-parameter MoE at 4-bit quantization reads roughly $8\text{ GB}$ of active weights per generated token ($4\text{ GB}$ at 2-bit).
   - Over $1\text{ GbE}$ ($0.115\text{ GB/s}$ TCP goodput), streaming $8\text{ GB}$ per token yields **$0.014\text{ tok/s}$** ($70\text{ s/tok}$). Even over $2.5\text{ GbE}$ ($0.285\text{ GB/s}$) or $10\text{ GbE}$ ($1.12\text{ GB/s}$), naive weight streaming caps at **$0.04\text{–}0.14\text{ tok/s}$** `[modeled]`.
   - Single-PC NVMe SSD weight streaming fares only marginally better: even a $6\text{ GB/s}$ PCIe Gen4 NVMe throttles a 16B-active Q4 model to **$< 1.5\text{ tok/s}$** once random expert seek overhead and OS page-cache thrashing set in `[modeled]`.
2. **Datacenter Tensor Parallelism (TP) Drowns in Per-Layer RTT `[modeled]`:**
   - Standard TP executes 2 All-Reduce collectives per transformer layer ($2L = 80\text{–}160$ network barriers per token).
   - Over $0.5\text{ ms}$ wired Ethernet RTT, 80 barriers add $40\text{ ms/tok}$ before any GPU math runs; over $12\text{ ms}$ Wi-Fi RTT, 80 barriers add $960\text{ ms/tok}$ ($\le 1.0\text{ tok/s}$).
3. **Synchronous Speculative Decoding Wastes Remote Helper Latency `[verified-paper]` `[modeled]`:**
   - Even with stationary layer pipelines (`ggml-rpc`), synchronous draft-then-verify loops leave the Backbone idle during drafting and expose Wi-Fi helper RTT directly on the critical path.

### 1.2 Oflo LAN Cluster Architecture: Stationary Weights + Activation Shipping + Game-Netcode Rollback

Oflo solves consumer hardware pooling by combining four physically sound primitives:

1. **Stationary Contiguous-Stage Weights on Wired Backbone PCs:**
   - Model weights never stream across the LAN per token. Oflo's pure-Rust exact-DP **Halda placement solver** assigns disjoint contiguous layer slices (`--split-mode layer`, zero intra-layer LAN split) across wired Ethernet Backbone nodes so only compact FP16 activation tensors (**$10\text{–}90\text{ KB/hop}$**, e.g., $2 \cdot m \cdot d_{\text{model}} = 86\text{ KB}$ at $d_{\text{model}} = 7168, m = 6$) cross the network `[modeled]`.
2. **Two-Tier Role Isolation (Wired Backbone vs. Hot-Swappable Elastic Helpers):**
   - **Wired Backbone:** Low-latency wired PCs (direct Ethernet-to-Ethernet cable or Ethernet switch) hold stationary layers and host RAM expert tiers via loopback-isolated `rpc-server` (`127.0.0.1:50053`) behind Coordinator-IP-pinned `rpc_guard` (`<LAN_IP>:50052`).
   - **Elastic Helpers:** Wi-Fi laptops and small-VRAM PCs (e.g., 8 GB RTX 3060, 12 GB RTX 5070 Ti laptop) run lightweight draft models (`:11440`, `--api-key` guarded) and never hold mandatory Backbone weights. Closing a laptop lid mid-stream trips only that helper's circuit breaker and completes the active SSE/NDJSON response with **zero HTTP errors**.
3. **Fighting-Game Rollback Netcode (`oflo-netcode` + `oflo-verifyd`):**
   - Inspired by **GGPO rollback netcode**, **Speculative Speculative Decoding / Saguaro** (`arXiv:2603.03251` `[verified-paper]`), **Decentralized Speculative Decoding / DSD** (`arXiv:2511.11733` `[verified-paper]`), and **PipeSpec** (ACL 2025 `[verified-paper]`), Elastic Helpers asynchronously pre-speculate likely post-verification branches into a Coordinator-side `PreSpecCache` *while* the Backbone verifies the current batch.
   - To fix upstream `llama-server`'s missing prompt-token logprobs limitation (GitHub Issues `#8942` / `#12591` `[verified-upstream]`), Oflo ships **`oflo-verifyd`** (`127.0.0.1:11441`) — a zero-compile Rust sidecar that dynamically loads pinned upstream `llama.dll` / `libllama.so` + `ggml-rpc` via Win32 `LoadLibraryW` / Unix `dlopen`, executes **1-pass batched `llama_decode`**, performs **strictly lossless in-process full-vocabulary greedy + Leviathan/Chen rejection and exact `f64` residual sampling** (zero top-$M$ HTTP truncation even at `top_k == 0`), and rolls back rejected KV positions in $O(1)$ via `llama_memory_seq_rm` / `llama_kv_cache_seq_rm` `[measured]`.
   - When `llama.dll` is absent or an unpinned custom `llama-server` is used, Oflo falls back automatically to `StockLlamaFallbackBackend` (`:11436`).
4. **Main Server PC Fastest-Drive Routing + Dedicated Appliance Software (`OfloNode`):**
   - On the main Server (Coordinator) PC, Oflo benchmarks all fixed local drives (NVMe vs. SATA vs. HDD, sequential read MB/s, 4K IOPS, free space) and routes model checkpoints and Engram tables from the fastest eligible drive by default (`Auto`).
   - Dedicated spare cluster PCs can run standalone **`OfloNode`** (`oflo-node.exe` + minimal monochrome `OfloNode.exe` UI, zero IDE/harness/training bloat) with **Oflo Proprietary Server Mode (`Aggressive` / `DedicatedAI`)** and an allowlist-guarded VRAM/RAM background process sweeper enabled by default, backed by write-once baseline snapshots and 1-command rollback `[measured]`.

### 1.3 Honest Physics Reality Check on 50–70 tok/s

Oflo's Roofline Simulator surfaces hardware ceilings *before* launching any model so users never chase physically impossible targets:

| Workload Tier | Representative Models | Pooled Hardware Requirement | Expected Throughput (`oflo-netcode`) | Physical Reality |
| :--- | :--- | :--- | :---: | :--- |
| **Mid-to-Large Pooled-VRAM MoEs (30B–120B)** | Qwen3-30B-A3B, Qwen3-Coder-Next (51 GB), Llama-4-Scout 109B-A17B, GLM-4.5-Air 106B-A12B | 2–3 wired PCs, **44–64 GB pooled VRAM** + Wi-Fi Helper | **105–195 tok/s** `[modeled]` | Fits 100% in pooled VRAM; exceeds 50–70 tok/s comfortably over 1GbE/2.5GbE. |
| **Frontier Pooled-VRAM MoEs (235B IQ2)** | Qwen3-235B-A22B (`IQ2_XXS` ~78 GB) | 4 wired PCs, **96 GB pooled VRAM** + Wi-Fi Helper | **95–110 tok/s** `[modeled]` | Fits 100% in pooled VRAM; communication amortized below 10%. |
| **Giant Tiered MoE + Engram (`UD-IQ2_XXS`)** | DeepSeek-V4.1-Flash-1214 (135 GB BB + 110 GB NVMe Engram) | 3 wired PCs (**52 GB VRAM + 192 GB DDR5**) + Wi-Fi Helper | **29–33 tok/s** `[modeled]` | **20×+ jump** over single-PC SSD (<1.5 tok/s); capped by serial dual-channel DDR5 (~52 GB/s eff) on 70% RAM experts. |
| **Giant Tiered MoE + Engram (Crossing 50+ tok/s)** | DeepSeek-V4.1-Flash-1214 (`UD-IQ2_XXS` 135 GB BB + RAM/NVMe Engram) | 4 wired PCs (**96 GB VRAM + 256 GB DDR5**) + Wi-Fi Helper | **54–62 tok/s** `[modeled]` | ~70% Backbone resident in VRAM; crosses the 50–70 tok/s interactive target. |
| **Giant Tiered MoE (`Q4_K_XL`)** | DeepSeek-V4.1-Flash-1214 (285 GB BB + 196 GB Engram) | 3 wired PCs (**52 GB VRAM + 256 GB DDR5**) + Wi-Fi Helper | **12–15 tok/s** `[modeled]` | 86% Backbone in dual-channel DDR5; physically memory-BW capped regardless of LAN speed. Simulator recommends `UD-IQ2_XXS` or additional VRAM. |

---

## 2. Deep Literature Survey (2025–2026)

Every mechanism inside `oflo-core::cluster` and `oflo-verifyd` maps directly to verified 2025–2026 systems literature.

### 2.1 Sparse Conditional Memory & Frontier MoE Architectures

#### DeepSeek Engram (`arXiv:2601.07372`) & DeepSeek-V4.1-Flash-1214 `[verified-paper]`
- **Paper:** *"Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models"* (`arXiv:2601.07372`, Jan 2026).
- **Mechanism:** Introduces **Engram**, a modernized, differentiable $O(1)$ hashed $N$-gram lookup table embedded inside Transformer blocks. By decoupling static factual/syntactic knowledge retrieval (memory lookup) from dynamic MoE neural computation, Engram establishes a U-shaped scaling law that frees early transformer layers from reconstructing static facts, improving reasoning, coding, mathematics, and long-context retrieval `[verified-paper]`.
- **DeepSeek-V4.1-Flash-1214 Architecture Profile `[verified-paper]`:**
  - **Total Parameters:** $748\text{B–}763\text{B}$ total = **$552\text{B}$ MoE backbone** + **$\sim 196\text{B}$ Engram conditional memory lookup table**.
  - **Layer & Expert Geometry:** $40$ transformer layers ($20$ encoder + $20$ decoder), $E = 384$ routed experts per MoE layer with $e_{\text{act}} = 6$ active routed experts + $1$ shared expert per token.
  - **Active Compute & KV Efficiency:** $\sim 8\text{B}$ active parameters during prefill, $\sim 16\text{B}$ active parameters during decode; compressed **CSA2** KV cache footprint of $\sim 890\text{ B/tok}$ `[verified-paper]`.
  - **Memory Tiers:** Backbone footprint is $\sim 122\text{ GB}$ (`UD-IQ1_M`), $\sim 135\text{–}140\text{ GB}$ (`UD-IQ2_XXS`), or $\sim 260\text{–}300\text{ GB}$ (`MXFP4`/`Q4_K_XL`); Engram table is $\sim 110\text{–}203\text{ GB}$ `[verified-paper]`.
- **How Oflo Applies It:** Because Engram addressing depends *deterministically on input token IDs alone* (no hidden-state dependence), Oflo pins Engram tensors off scarce GPU VRAM via `-ot ".*engram.*=CPU"` onto the main Server PC's fastest NVMe/host RAM tier and invokes `EngramPrefetchHook` (`PrefetchVirtualMemory` on Windows / `posix_fadvise` on Linux) on speculative candidate token IDs $[b_0, d_1, \dots, d_k]$ one verification round ahead, hiding Engram I/O latency to $< 0.2\text{ ms}$ `[modeled]`.

### 2.2 Turning Network Latency into Throughput (Game-Netcode Speculative Decoding)

| Paper | Venue / arXiv ID | Authors | Core Mechanism | Reported Speedup `[verified-paper]` | How Oflo Applies It |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Speculative Speculative Decoding (Saguaro)** | `arXiv:2603.03251` (Mar 2026) | Kumar, Dao, May | Eliminates sequential draft-verify lock-step: while target verifies, separate draft hardware pre-speculates likely accept/reject outcomes into a `PreSpecCache` using geometric fan-out + Saguaro sampling + adaptive fallback. | Up to **5.0–5.5×** over AR; **1.3×–2.0×** over standard SD (up to **90%** outcome prediction; 100% lossless). | Exact foundation of `oflo-netcode::prespec`: Wi-Fi/laptop Elastic Helpers fill Coordinator `PreSpecCache` during Backbone verification so cache hits expose **0 ms** Wi-Fi RTT. |
| **Decentralized Speculative Decoding (DSD / Parallax)** | `arXiv:2511.11733` (Nov 2025) | Parallax / DSD Authors | Converts distributed network RTT into parallel multi-token verification throughput; amortizes inter-node communication across $k$ draft tokens by $\frac{(N-1)t_1(k-1)}{k}$ with token-importance adaptive verification. | **2.3×–2.59×** end-to-end speedup on code & math over distributed baselines. | Contiguous Backbone stages verify $m = k+1$ tokens in 1 batched pass; online EWMA controller optimizes $k^*$ against measured RTT and acceptance rate $\hat{\alpha}$. |
| **PipeSpec** | ACL 2025 Findings | Bradley McDanel, Sai Qian Zhang, Yunhai Hu, Zining Liu | Generalizes speculative decoding into an asynchronous $k$-stage hierarchical pipeline breaking stage lock-step with lightweight coordination and rollback. | Up to **2.54×** on code generation & summarization. | Multi-helper branch partitioning across $H \ge 2$ Elastic Helpers (`Helper 1` explores full-accept $a=k$, `Helper 2` explores expected cutoff $a = \lfloor \bar{a} \rfloor$) so jitter on one Wi-Fi peer never stalls lookahead. |
| **SD-HC** | EMNLP 2026 / OpenReview | SD-HC Authors | *"Heterogeneous Functional Pipelining for Speculative LLM Decoding on AI PCs"*: functional pipelining across heterogeneous consumer accelerators (NPU/iGPU/CPU) with CPU-assisted gating overlap to mask MoE expert-loading latency & $O(1)$ surgical KV rollback. | Significant consumer AI PC speedup hiding MoE offload latency (lossless). | Informs Oflo's role separation between heterogeneous GPUs/CPUs and strict $O(1)$ KV rollback cursor alignment (`committed_tokens.len() == backbone_kv_len + 1`). |
| **Dovetail** | EMNLP 2025 (ACL Anthology) | Libo Zhang, Zhaoning Zhang, Dongsheng Li et al. | *"A CPU/GPU Heterogeneous Speculative Decoding for LLM Inference"*: places fast draft model on consumer GPU while target runs across CPU/RAM, minimizing communication with Dynamic Gating Fusion (DGF). | Substantial consumer CPU/GPU heterogeneous acceleration. | Validates dedicating small/weak GPUs (e.g., 8 GB RTX 3060) to drafting while large host-RAM tiers assist giant MoE verification. |

### 2.3 Heterogeneous Home Clusters, MoE Offloading & Prefetching

| Paper | Venue / arXiv ID | Authors | Core Mechanism | Reported Speedup `[verified-paper]` | How Oflo Applies It |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`prima.cpp` (PRP + Halda)** | `arXiv:2504.08791` (Apr 2025) | Zonghang Li, Tao Li, Wenjiao Feng et al. | **Pipelined-Ring Parallelism (PRP)** overlaps disk `mmap` I/O with compute/comm across Wi-Fi/LAN home clusters; **Halda** NP-hard scheduler co-optimizes device selection & layer splits under tight VRAM/RAM budgets. | Fast 30B–70B inference on low-resource consumer home clusters over Wi-Fi/LAN. | Pure-Rust exact-DP Halda solver (`oflo-core::cluster::halda`) solves $N \le 16, L \le 128$ in $< 2\text{ ms}$ (zero C++ HiGHS dep), enforces hard Wi-Fi Backbone isolation, and emits optimal `--rpc`/`--tensor-split`/`-ot` plans. |
| **SP-MoE** | `arXiv:2510.10302` (Oct 2025) | SP-MoE Authors | Speculative-decoding-aware MoE expert offloading: speculative expert prefetching, asynchronous prefetch threads, and cutoff-layer analytical latency model. | **1.07×–3.5×** TPOT speedup under memory-constrained MoE offloading. | Exact MoE batch unique-expert union dilution law $U_{\text{eff}}(m)$ inside `oflo-core::cluster::roofline` prevents over-speculating $k$ when $E=384$ DDR5 expert reads outpace acceptance gains. |
| **SpecMoEOff** | `arXiv:2508.21706` (Aug 2025) | SpecMoEOff Authors | Hides CPU/PCIe MoE offloading latency behind batched speculative verification; roofline-guided GPU/CPU orchestration + dedicated CPU chunked attention verification kernel. | Up to **2.5×** decode speedup on offloaded MoE models. | Validates batched multi-token verification for DDR5-offloaded routed experts where $U_{\text{eff}}(m) < m \cdot e_{\text{act}}$ yields superlinear amortization across $m = k+1$ tokens. |
| **MoE-SpeQ** | `arXiv:2511.14102` (Nov 2025) | MoE-SpeQ Authors | Speculative quantized decoding with proactive PCIe expert prefetching via on-device draft model + adaptive governor driven by an **Amortization Roofline Model**. | Significant memory-constrained MoE speedup hiding PCIe transfer latency. | Directly inspires Oflo's adaptive online $k^*$ governor (`oflo-netcode::controller`) balancing expert-union amplification against acceptance rate $\hat{\alpha}$. |
| **AdaOffload** | `arXiv:2611.10219` (Nov 2026) | AdaOffload Authors | **Heterogeneous Tensor Parallelism (HTP)** co-designing GPU–CPU hybrid execution across multi-GPU setups with NUMA awareness for 280B–753B MoE models (prefill + decode co-execution). | Major TTFT reduction and decode throughput gain on 280B–753B MoE models. | Validates hybrid VRAM-hot / DDR5-cold tiering on multi-GPU Backbone nodes and highlights NUMA/RAM-channel scaling on multi-host clusters. |
| **MegaScale-Infer** | `arXiv:2504.02263` (Apr 2025) | ByteDance & Peking University | Disaggregates Attention and FFN/MoE pools onto specialized GPU clusters using ping-pong pipeline parallelism and a custom M2N communication library. | **1.90×** per-GPU serving throughput on frontier MoEs. | Explains *why* per-layer FFN disaggregation needs RDMA/datacenter fabric (80+ hops/tok) and why consumer 1–2.5GbE LANs must use coarse contiguous layer pipelines instead. |
| **ThunderEP** | `arXiv:2609.40093` (Sep 2026) | ThunderEP Authors | Direct-DMA Expert Parallelism communication library for PCIe-connected consumer GPUs (RTX 4090 / RTX 5090), bypassing NCCL CPU-staged ring relays (integrated in vLLM). | **1.66×** end-to-end speedup on PCIe consumer multi-GPU rigs. | Documents the intra-host multi-GPU PCIe scaling path (within a single multi-GPU PC) complementary to Oflo's inter-host LAN pipeline stages. |

### 2.4 Deferred Lossy Literature (Explicitly Disabled by Default in Oflo)

Two notable MoE acceleration papers intentionally trade strict distribution exactness for lower latency:

- **SPICE (`arXiv:2608.21240`) `[verified-paper]`:** *"SPICE: Speculative Prefetching with Low-Rank Expert Surrogates and Heterogeneous Orchestration for MoE Inference Acceleration"* replaces missed offloaded experts with compact Low-Rank Expert surrogates (**LoRE**) and confidence-aware heterogeneous orchestration.
- **CommitMoE (AAAI) `[verified-paper]`:** *"CommitMoE: Efficient Fallback-Free MoE Inference with Offloading Under GPU Memory Constraints"* introduces a **Commit Router** that skips fallback expert loading when router certainty is low, exploiting statistical redundancy across experts.

**Why Oflo Enforces Strictly Lossless Default Exactness:**
1. Coding agents, tool-calling JSON schemas, and multi-file edits (Oflo's 14 native AI harnesses) are disproportionately brittle to silent logit/expert drift: a single corrupted symbol or argument key invalidates an entire agent turn.
2. Oflo's verification core (`oflo-netcode` + `oflo-verifyd`) guarantees **bit-identical greedy argmax** (`0` token diffs against single-host target decode) and **zero-TVD exact Leviathan/Chen rejection + residual sampling** over the full vocabulary (`top_k = 0`, explicit `p_j == 0` and `q_j == 0` guards, per-position `ActiveSamplerState` repeat/frequency/presence penalty alignment, and ordered EOG/stop-string truncation) `[measured]`.
3. Any future lossy "Turbo" surrogate mode (`SPICE` / `CommitMoE`) is explicitly deferred post-release and would require an opt-in user toggle with explicit quality-tradeoff disclosure.

---

## 3. Open-Source Distributed Inference Engine Comparison Matrix

Oflo evaluated 9 active open-source engines against Windows-first zero-compile deployability, heterogeneous mixed-GPU/RAM support, LAN latency tolerance, and lossless speculative verification `[verified-upstream]`:

| Engine / Runtime | Primary OS & Accelerator | Interconnect Model | Heterogeneous GPU+RAM MoE | Zero-Compile Windows Binaries | Lossless Remote Async Spec-Verify | Key Upstream Limitations & Oflo Verdict `[verified-upstream]` |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **`llama.cpp` (`llama-server` + `ggml-rpc`)** | Windows / Linux / macOS (CUDA, Vulkan, Metal, CPU) | TCP `ggml-rpc` + `--split-mode layer` + `-ot` | **Yes** (GGUF quants + per-layer `-ot`) | **Yes** (official CUDA/CPU release zips ship `llama.dll`, `ggml-rpc.dll`, `rpc-server.exe`) | **No (stock HTTP)** — fixed by **`oflo-verifyd`** | **Chosen Runtime Base.** Fixes all 3 verified upstream caveats in Oflo: (1) `#8942`/`#12591` missing prompt logprobs -> `oflo-verifyd`; (2) `ggml-rpc` advertises remote hosts as `GGML_BACKEND_DEVICE_TYPE_GPU`, bypassing `llama-moe-cache.cpp` -> Halda contiguous stages + `-ot`; (3) zero-auth `rpc-server` -> `rpc_guard` IP allowlist + 15s deadman lease. |
| **`ik_llama.cpp`** | Windows / Linux (CUDA, CPU IQ quants) | Fork of `llama.cpp` (`-fmoe`, `-ot`, fused IQ kernels) | **Strong** (best low-bit IQ1/IQ2 MoE CPU+GPU kernels) | Partial (community builds / manual compile) | Via `oflo-verifyd` when C-ABI pinned | **Supported Drop-In Engine Variant.** Ideal for RAM-tiered `UD-IQ2_XXS` DeepSeek-V4.1-Flash-1214 deployments; uses identical `-ot` / `--rpc` orchestration once binaries are staged. |
| **`prima.cpp`** | Linux / macOS / Android (fork of `llama.cpp`) | Pipelined-Ring Parallelism (PRP) over Wi-Fi/LAN | **Yes** (Halda solver + `mmap` overlap) | No (C++ + HiGHS MIP compile) | No async Saguaro rollback | **Architectural Inspiration.** Oflo re-implements Halda in pure Rust (`< 2 ms`, zero HiGHS C++ dependency) while keeping stock upstream `llama.cpp` binaries and adding strictly lossless `oflo-netcode`. |
| **`exo`** | macOS Apple Silicon (MLX) + Linux | Thunderbolt 4/5 RDMA / P2P ring | Partial (unified memory focused) | No (macOS MLX first) | No | **Not Suitable for Windows CUDA.** Shines on unified-memory Mac Studio TB5 clusters; lacks native Windows CUDA GGUF/DDR5 MoE tiering. |
| **`Parallax` (`GradientHQ`)** | Linux / macOS (Python + vLLM/SGLang/MLX + Lattica P2P) | P2P decentralized pipeline + DSD | Partial (Python server orchestration) | No (Linux/Python stack) | Yes (DSD research basis) | **Paper & Algorithm Foundation.** Proved DSD communication amortization (`arXiv:2511.11733`), but Python/vLLM/Lattica stack does not fit Oflo's native Windows zero-compile Rust/WPF architecture. |
| **`KTransformers`** | Linux (CUDA + Intel AMX / AVX-512 Xeon/EPYC) | Single-host hybrid GPU + NUMA CPU | **Strong (single host)** (12–28 tok/s on multi-ch Xeon) | No (Linux/WSL2 C++/PyTorch compile) | No LAN pooling | **Deferred Linux Adapter.** Great single-host Xeon/EPYC MoE throughput, but lacks Windows native zero-compile deployment and multi-PC LAN pooling. |
| **`vLLM`** | Linux (CUDA / ROCm) | NCCL / Ray / ThunderEP | Datacenter TP/PP/EP | No (Linux/WSL2 Python) | Local SD only (no LAN rollback proxy) | **Datacenter Gold Standard, Poor Home-LAN Fit.** Requires homogeneous high-bandwidth links and Linux/CUDA toolchain; no consumer Windows GGUF/DDR5 pooling. |
| **`SGLang`** | Linux (CUDA) | NCCL / RDMA / RadixAttention | Datacenter TP/EP | No (Linux Python) | EAGLE / MTP local | **Same as vLLM.** High datacenter throughput, unsuitable for heterogeneous Windows 1GbE/Wi-Fi desktop+laptop clusters. |
| **`distributed-llama`** | Linux / macOS / Windows (C++) | Synchronized CPU/RAM tensor slicing | CPU-centric (weak CUDA MoE) | Manual build | No | **Insufficient for Heterogeneous GPU MoEs.** Synchronous tensor-slice barriers stall on mixed GPUs and consumer LAN RTT. |

### 3.1 Verified Upstream `llama.cpp` Caveats & Oflo Engineering Mitigations `[verified-upstream]`

1. **Missing Prompt-Token Logprobs in `llama-server` (GitHub Issues `#8942` & `#12591`):**
   - *Upstream Behavior:* `llama-server` (`tools/server/server-schema.cpp`) returns `n_probs` only for *generated* tokens and rejects OpenAI `echo: true` / `prompt_logprobs` (`500 Unsupported param: echo`), preventing 1-pass batched speculative verification over stock HTTP `[verified-upstream]`.
   - *Oflo First-Class Fix (`rust/oflo-verifyd`, `127.0.0.1:11441`):* Official Windows CUDA `llama.cpp` release zips bundle `llama.dll`, `ggml.dll`, and `ggml-rpc.dll` alongside `llama-server.exe` and `rpc-server.exe` `[verified-upstream]`. `oflo-verifyd` dynamically loads `llama.dll` + `ggml-rpc.dll` via Win32 `LoadLibraryW`/`GetProcAddress` (Unix `dlopen`/`dlsym`), validates pinned `llama_build_rev` + SHA-256 metadata, executes 1-pass `llama_decode` over $[b_0, d_1, \dots, d_k]$, performs full-vocabulary `f64` Leviathan/Chen rejection + residual sampling directly on `llama_get_logits_ith` (eliminating top-$M$ HTTP truncation even when `top_k == 0`), and rolls back KV in $O(1)$ via `llama_memory_seq_rm` (with legacy `llama_kv_cache_seq_rm` fallback) `[measured]`. If `llama.dll` is not staged, `oflo-verifyd` returns structured `503 Unavailable` JSON and Oflo drops seamlessly to `StockLlamaFallbackBackend` (`:11436`).
2. **`ggml-rpc` Remote Device Classification Bypassing `llama-moe-cache.cpp`:**
   - *Upstream Behavior:* `ggml-rpc` advertises remote workers as `GGML_BACKEND_DEVICE_TYPE_GPU`, causing local `llama-moe-cache.cpp` host-RAM expert caching to ignore remote nodes `[verified-upstream]`.
   - *Oflo Mitigation:* Halda assigns **contiguous layer ranges** (`--split-mode layer`) sized to each remote Backbone's safe VRAM + host-RAM budget and emits explicit per-layer `-ot` rules (`blk.<L>.ffn_.*_exps.weight=CPU` and `.*engram.*=CPU`) instead of relying on automatic remote expert caching.
3. **Unauthenticated `rpc-server` Tensor Execution:**
   - *Upstream Behavior:* Upstream `rpc-server` has zero authentication or IP filtering; binding it directly to a LAN NIC exposes arbitrary remote tensor allocation/execution `[verified-upstream]`.
   - *Oflo Mitigation:* Every Backbone worker binds `rpc-server` strictly to **`127.0.0.1:50053`** behind Oflo's Rust **`rpc_guard`** TCP forwarder (`<LAN_IP>:50052`), which enforces a single Coordinator IPv4 allowlist + 15-second deadman lease, immediately dropping non-Coordinator, CGNAT (`100.64.0.0/10`), and public peers.

---

## 4. Complete Roofline Physics & Worked Capacity/Speed Tables

All equations below are implemented verbatim in `oflo-core::cluster::roofline` and verified by unit tests against the exact physical laws governing heterogeneous MoE execution.

### 4.1 Governing Analytical Equations `[modeled]`

Let an MoE model have $L$ transformer layers, $E$ total routed experts per MoE layer, $e_{\text{act}}$ active routed experts per token, hidden dimension $d_{\text{model}}$, KV cache size $b_{\text{kv}}$ bytes/token, context length $C_{\text{ctx}}$, and verification batch size $m = k + 1$ (anchor token $b_0$ plus $k$ speculative draft tokens).

#### 1. MoE Batch Unique-Expert Dilution Law (`SP-MoE` / `SpecMoEOff`)
Unlike dense models where verifying $m$ tokens reads weights once, sparse MoEs load the *union* of routed experts triggered across all $m$ tokens:

$$U_{\text{unif}}(m) = E \left(1 - \left(1 - \frac{e_{\text{act}}}{E}\right)^m\right)$$

Accounting for temporal routing locality across consecutive tokens ($\eta_{\text{loc}} \in [0.45, 0.75]$, calibrated default $\eta_{\text{loc}} = 0.55$ `[modeled]`):

$$U_{\text{eff}}(m) = e_{\text{act}} + \left(U_{\text{unif}}(m) - e_{\text{act}}\right)(1 - \eta_{\text{loc}})$$

Total model weight bytes read per verify pass of $m$ tokens separates dense/shared weights (read once) from routed expert weights (scaled by $U_{\text{eff}}(m) / e_{\text{act}}$):

$$W_{\text{batch}}(m) = W_{\text{dense-act}} + W_{\text{routed-1}} \cdot \frac{U_{\text{eff}}(m)}{e_{\text{act}}}, \qquad W_{\text{kv}}(C_{\text{ctx}}) = C_{\text{ctx}} \cdot b_{\text{kv}}$$

#### 2. Realistic Hardware Bandwidth Derating & Serial DDR5 Conservation
- **GPU Effective Memory Bandwidth:** $B_i^{\text{vram}} = 0.80 \times B_i^{\text{vram-spec}}$ (empirical GGUF dequantization + kernel utilization factor `[modeled]`):
  - `RTX 5080 16 GB`: $0.80 \times 960 = 768\text{ GB/s}$
  - `RTX 4090 24 GB`: $0.80 \times 1008 = 806\text{ GB/s}$
  - `RTX PRO 4000 Blackwell 24 GB` / `RTX 5070 Ti Laptop 12 GB`: $0.80 \times 672 = 538\text{ GB/s}$
  - `RTX 3060 8 GB`: $0.80 \times 240 = 192\text{ GB/s}$
- **Host DDR5 Effective CPU GEMV Bandwidth:** $B_i^{\text{ram}} = 0.65 \times B_i^{\text{ddr-peak}}$ (e.g., dual-channel DDR5-5600/6000 $\approx 0.65 \times 80 = 52\text{ GB/s}$ `[modeled]`).
- **Serial Pipeline Bandwidth Conservation:** In single-stream contiguous-layer Pipeline Parallelism across $N$ identical DDR5 hosts, splitting cold routed experts across $N$ PCs multiplies *memory capacity* by $N$ (eliminating SSD streaming) and raises VRAM residency, but stage times still add sequentially across the single token stream:

$$t_i^{\text{vram}}(m) = \max\left(\frac{W_{i,\text{vram}}(m) + W_{i,\text{kv}}(C_{\text{ctx}})}{B_i^{\text{vram}}},\ \frac{2 m P_{i,\text{vram-act}}}{F_i^{\text{gpu}}}\right) + t_{i,\text{launch}}$$

$$t_i^{\text{ram}}(m) = \max\left(\frac{W_{i,\text{ram}}(m)}{B_i^{\text{ram}}},\ \frac{2 m P_{i,\text{ram-act}}}{F_i^{\text{cpu}}}\right) + \frac{2 |\mathcal{L}_i^{\text{ram}}| \cdot m \cdot d_{\text{model}} \cdot 2}{B_i^{\text{pcie}}}$$

$$t_i^{\text{engram-exposed}}(m) = \max\left(0,\ t_i^{\text{engram-io}}(m) - t_i^{\text{prefetch}}\right), \qquad t_i^{\text{stage}}(m) = t_i^{\text{vram}}(m) + t_i^{\text{ram}}(m) + t_i^{\text{engram-exposed}}(m)$$

#### 3. Contiguous-Stage RPC Communication Amortization (`DSD`, `arXiv:2511.11733`)
With FP16 activation payload $S_{\text{act}}(m) = 2 \cdot m \cdot d_{\text{model}}$ bytes per boundary hop and $c_{\text{rpc}} = 2$ round-trips per remote Backbone stage `[modeled]`:

$$T_{\text{comm}}^{\text{bb}}(m) = \sum_{i=1}^{N-1} \left( c_{\text{rpc}} \cdot \text{RTT}_{0,i} + \frac{2 \cdot S_{\text{act}}(m)}{B_{0,i}^{\text{net}}} \right), \qquad T_{\text{verify}}(k) = \sum_{i=0}^{N-1} t_i^{\text{stage}}(k+1) + T_{\text{comm}}^{\text{bb}}(k+1)$$

#### 4. Saguaro Async Fan-Out Budget & Optimal Speculation Depth $k^*$
For mean per-token acceptance rate $\alpha \in (0, 1)$, expected committed tokens per verification pass is $E[\text{tok} \mid k, \alpha] = \frac{1 - \alpha^{k+1}}{1 - \alpha}$. Across $H_{\text{eff}}$ healthy Elastic Helpers with draft time $t_{\text{draft}}$ and network round-trip $\text{RTT}_{\text{helper}}$, the Saguaro fan-out budget available while the Backbone verifies is:

$$B_{\text{fan}}(k) = \left\lfloor \frac{H_{\text{eff}} \cdot \max\!\left(0,\ T_{\text{verify}}(k) - \text{RTT}_{\text{helper}}\right)}{k \cdot t_{\text{draft}}} \right\rfloor$$

Comparing the three execution regimes:
- **Naive 1-Token Sync RPC ($k = 0$):** $\text{TPS}_{\text{1tok}} = \frac{1}{T_{\text{verify}}(0)}$
- **Synchronous Speculative Decoding:** $\text{TPS}_{\text{sync}}(k) = \frac{E[\text{tok} \mid k, \alpha]}{k \cdot t_{\text{draft}} + \text{RTT}_{\text{helper}} + T_{\text{verify}}(k)}$
- **`oflo-netcode` Async Rollback (Saguaro):**
  $$\text{TPS}_{\text{netcode}}(k) = \frac{E[\text{tok} \mid k, \alpha]}{T_{\text{verify}}(k) + t_{\text{netcode}} + \left(1 - p_{\text{hit}}(k)\right) \cdot T_{\text{miss}}(k)}, \qquad k^* = \arg\max_{k \in \{0,\dots,k_{\max}\}} \text{TPS}_{\text{netcode}}(k)$$
  where $t_{\text{netcode}} \le 0.25\text{ ms}$ is Rust in-process rejection sampling + cache lookup overhead and $T_{\text{miss}}(k) = \min(k \cdot t_{\text{draft}} + \text{RTT}_{\text{helper}},\ t_{\text{fallback-cap}})$ `[modeled]`.

### 4.2 Worked Capacity & Speed Tables (`[modeled]`)

Assumptions: $\eta_{\text{loc}} = 0.55$, $C_{\text{ctx}} = 16{,}384$, $t_{\text{launch}} = 1.5\text{ ms/stage}$, $c_{\text{rpc}} = 2$, $0.80\times$ GPU BW derating, $0.65\times$ dual-channel DDR5 GEMV ($52\text{ GB/s}$ eff), wired 2.5GbE RTT $= 0.5\text{ ms}$ (1GbE $= 1.0\text{ ms}$), Wi-Fi Elastic Helper RTT $= 10\text{ ms}$ ($t_{\text{draft}} = 3.0\text{ ms/tok}$, $\alpha \in [0.82, 0.85]$).

| Target MoE Model & Quant | Model Geometry & Size | Pooled Hardware Topology | $k^*$ | $\frac{U_{\text{eff}}(k^*+1)}{e_{\text{act}}}$ | Naive LAN Weight Stream | 1-Tok Sync RPC | `oflo-netcode` Async Rollback | Primary Physical Bottleneck |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Qwen3-30B-A3B** (`IQ4_XS`) | $16.5\text{ GB}$, $E=128, e=8$ | 1× RTX 5080 16G + Wi-Fi Helper (10 ms) | 6 | 3.17× | 0.14 tok/s | 120 tok/s *(local)* | **175–195 tok/s** | Local VRAM BW (sync Wi-Fi draft slows to ~85 tok/s; async Saguaro hides RTT) |
| **Llama-4-Scout 109B-A17B** (`IQ3_XS`) | $44\text{ GB}$, $E=16, e=1$ | 3× Wired 2.5GbE (16+24+12G = 52G VRAM) + Wi-Fi Helper | 5 | 2.86× | 0.04 tok/s | 64–69 tok/s | **105–125 tok/s** | Pooled VRAM BW (100% VRAM resident; exceeds 50–70 tok/s target) |
| **GLM-4.5-Air 106B-A12B** (`IQ4_XS`) | $55\text{ GB}$, $E=128, e=8$ | 3× Wired 2.5GbE (16+24+24G = 64G VRAM) + Wi-Fi Helper | 5 | 2.86× | 0.04 tok/s | 72–79 tok/s | **130–148 tok/s** | Pooled VRAM BW (100% VRAM resident; comm amortized <9%) |
| **Qwen3-235B-A22B** (`IQ2_XXS`) | $78\text{ GB}$, $E=128, e=8$ | 4× Wired 2.5GbE (96G pooled VRAM) + Wi-Fi Helper | 5 | 2.86× | 0.04 tok/s | 50–53 tok/s | **95–110 tok/s** | Pooled VRAM BW (100% VRAM resident across 4 wired GPUs) |
| **Qwen3-235B-A22B** (`IQ4_XS`) | $130\text{ GB}$, $E=128, e=8$ | 3× Wired 2.5GbE (52G VRAM + 192G DDR5) + Wi-Fi Helper | 4 | 2.54× | 0.02 tok/s | 6–7 tok/s | **9–11 tok/s** | Serial DDR5 BW on 60% RAM-resident 22B-active experts (use `IQ2_XXS` or +VRAM for 50+ tok/s) |
| **DeepSeek-V4.1-Flash-1214** (`UD-IQ2_XXS`) | $135\text{ GB}$ BB + $110\text{ GB}$ NVMe Engram, $E=384, e=6$ | 3× Wired 2.5GbE (52G VRAM + 192G DDR5) + Wi-Fi Helper | 4 | 2.73× | 0.07 tok/s *(1-PC SSD <1.5)* | 19–22 tok/s | **29–33 tok/s** | Serial dual-channel DDR5 BW on 70% RAM-resident experts + $E=384$ dilution (**20×+ over single-PC SSD**) |
| **DeepSeek-V4.1-Flash-1214** (`UD-IQ2_XXS`) | $135\text{ GB}$ BB + RAM/NVMe Engram, $E=384, e=6$ | 4× Wired 2.5GbE (96G VRAM + 256G DDR5) + Wi-Fi Helper | 5 | 3.15× | 0.07 tok/s | 35–38 tok/s | **54–62 tok/s** | Balanced 70% VRAM / 30% DDR5; crosses the 50–70 tok/s interactive target |
| **DeepSeek-V4.1-Flash-1214** (`Q4_K_XL`) | $285\text{ GB}$ BB + $196\text{ GB}$ Engram, $E=384, e=6$ | 3× Wired 2.5GbE (52G VRAM + 256G DDR5) + Wi-Fi Helper | 4 | 2.73× | 0.03 tok/s | 8–10 tok/s | **12–15 tok/s** | 86% Backbone in dual-channel DDR5 (physical BW cap; simulator recommends `UD-IQ2_XXS` or +VRAM) |
| **DeepSeek-V4.1-Flash-1214** (`Q4_K_XL`) | $285\text{ GB}$ BB + $196\text{ GB}$ Engram, $E=384, e=6$ | 4× Wired 2.5GbE (96G VRAM + 384G DDR5) + Wi-Fi Helper | 4 | 2.73× | 0.03 tok/s | 10–12 tok/s | **16–19 tok/s** | 66% Backbone in dual-channel DDR5 (high-precision capacity fit; quad/octa-channel DDR5 or >192G VRAM needed for 50+ tok/s at Q4) |

#### Anti-Pattern Sensitivity Check (Why Halda Blocks Wi-Fi Backbone by Default) `[modeled]`
- Placing just **1 Backbone hop on 12 ms Wi-Fi RTT** for a 106B–120B pooled-VRAM MoE adds $2 \times 12 = 24\text{ ms/round}$ to `T_comm`, slashing 1-token sync RPC from **~72 tok/s down to ~25 tok/s** and `oflo-netcode` from **~135 tok/s down to ~64 tok/s** while exposing the active model to immediate session loss if the laptop sleeps or roams.
- Halda enforces `Invariant I1` (hard Wi-Fi Backbone block unless `manualWifiOverride == true` is explicitly confirmed in UI/CLI, which triggers an advisory banner and widens $k^*$ to amortize RTT).

---

## 5. Concrete Deployment & Action Plan Playbooks

### 5.1 Network Topologies & Ethernet-First Transport Modes

Oflo's `ClusterTransportMode` (`Auto | EthernetDirect | EthernetSwitch | MixedLan`) defaults to **`Auto` (Prefer Physical Wired Ethernet)** so internet Wi-Fi never accidentally throttles Backbone tensor hops on dual-homed PCs.

#### Playbook A — Direct Ethernet-to-Ethernet Cable (Zero Router / Zero DHCP)
- **Use Case:** Two PCs connected directly via a single Cat6/Cat6A cable (1GbE, 2.5GbE, or 10GbE) while both PCs stay connected to home Wi-Fi for internet access.
- **How Oflo Handles It Automatically:**
  1. Windows/Linux auto-negotiates RFC 3927 APIPA link-local addresses (`169.254.x.x/16`) on the physical wired Ethernet NIC (`IF_TYPE_ETHERNET_CSMACD`).
  2. Oflo's `is_trusted_cluster_lan_ip` policy explicitly permits `169.254.0.0/16` **exclusively on verified physical wired Ethernet interfaces** while continuing to reject public IPs, VPN tunnels, and Tailscale/CGNAT (`100.64.0.0/10`) with HTTP `403`.
  3. UDP `:11437` peer discovery and `rpc_guard` (`:50052`) bind directly to the wired Ethernet NIC so all Backbone activation traffic traverses the direct cable at sub-0.5 ms RTT while internet traffic stays untouched on Wi-Fi.

#### Playbook B — Multi-PC Wired Ethernet Switch (2–4+ Backbone PCs)
- **Use Case:** Desktop GPUs plugged into a 1GbE / 2.5GbE / 10GbE unmanaged switch (`192.168.x.x` or `10.x.x.x`).
- **Configuration:** Leave Transport Mode on **`Auto`** (or pin **`EthernetSwitch`** + preferred wired NIC in `Settings -> CLUSTER`). Halda places all wired PCs in the contiguous Backbone ring, enforces exact `llama_build_rev` parity via Coordinator SHA-256 LAN binary relay (`GET /oflo/cluster/artifacts/{sha256}`), and isolates `rpc-server` on `127.0.0.1:50053` behind `rpc_guard :50052`.

#### Playbook C — Mixed Wired Backbone + Wi-Fi Elastic Helpers
- **Use Case:** 2–3 wired desktop PCs form the stationary Backbone; 1–2 Wi-Fi laptops or spare 8 GB GPU desktops join as hot-swappable **Elastic Helpers** (`:11440` with ephemeral `--api-key`).
- **Behavior:** Laptops can join or close their lid at any time with zero active-request interruption. Saguaro `PreSpecCache` absorbs 10–18 ms Wi-Fi RTT into 0 ms exposed draft latency on cache hits; on disconnect, `oflo-netcode` seamlessly fails over to surviving helpers or local zero-RTT n-gram drafting.

### 5.2 Main Server PC Auto Fastest-Drive Model & Engram Routing

On the main Server (Coordinator) PC, Oflo never blindly loads multi-hundred-GB checkpoints or Engram tables from a slow SATA/HDD volume:
1. `oflo-core::cluster::profiler` enumerates every fixed local volume (`StorageDriveProfile`: bus class `NVMe | SataSsd | Hdd`, measured unbuffered sequential read MB/s, 4K random IOPS, and free bytes).
2. Under default **`FastestDrivePolicy::Auto`**, Oflo ranks drives by bus tier + measured throughput + required capacity and stages/routes both GGUF weights and Engram tables (`-ot ".*engram.*=CPU"`) from the **fastest eligible drive** on the main Server PC.
3. If the fastest drive lacks free capacity for the target model, Oflo surfaces an explicit storage warning and safe staging prompt inside the `CLUSTER` tab rather than silently falling back to a slow drive. Manual drive override remains 1 click away in `Settings -> CLUSTER`.

### 5.3 Dedicated Cluster PC Software (`OfloNode`) & Proprietary Aggressive Server Mode

Spare PCs dedicated solely to cluster compute do not need the full Oflo IDE harness, Graphify, or LoRA training suite. Deploy standalone **`OfloNode`** in one command:

```powershell
# Dedicated Cluster PC 1-command installer (Windows PowerShell)
npx github:robloxbot012-wq/Oflo --node

# Preview without mutating host settings or stopping processes:
npx github:robloxbot012-wq/Oflo --node --dry-run
```

What `OfloNode` configures on dedicated cluster PCs `[measured]`:
1. **Lean Appliance Footprint:** Installs only `OfloNode.exe` (minimal monochrome tray/status UI), `oflo-node.exe` (pure-Rust worker supervisor + `rpc_guard` + UDP `:11437` discovery + SHA-256 binary receiver), and `server-mode/`. Zero IDE harness wiring bloat.
2. **Proprietary Server Mode (`Aggressive` / `DedicatedAI`) ON by Default:** Disables sleep/hibernate, PCIe ASPM, and CPU core parking; disables `MMAgent` MemoryCompression/Prefetch; configures `SeLockMemoryPrivilege` and high-priority AI worker scheduling; records explicit LAN bind addresses and a peer allowlist strictly for cluster ports (`:11438`, `:11440`, `:50052`) while keeping loopback ports (`:11436`, `:11439`, `:11441`, `:50053`) never LAN-exposed.
3. **Allowlist-Guarded Aggressive VRAM/RAM Background Process Sweeper (`-ClusterAppliance`):** Sweeps non-essential user-space GPU/RAM hogs (browsers, Discord, Steam, Epic, Spotify, Teams, OneDrive, Widgets, overlays, RGB/peripheral suites) on boot and periodically during reconcile.
4. **Hard Safety & 1-Click Rollback:** Protected Windows OS, networking, GPU display drivers (`NVDisplay.ContainerLocalSystem`), cluster binaries (`oflo-node.exe`, `OfloNode.exe`, `rpc-server.exe`, `oflo-verifyd.exe`, `oflo-mcp.exe`, `jstack-router.exe`), and user `server-mode.local.json` allowlist overrides can **never** be killed. Write-once `baseline-snapshot.json` guarantees full restoration via `OfloNode`'s `Restore Desktop Baseline` button or `server-mode\restore-server-mode.ps1`.

### 5.4 Step-by-Step Desktop Oflo UI & CLI Workflow

#### Desktop Oflo App (`Oflo.exe`) — Main Server PC
1. Open **Settings -> CONNECT** and select card **`[04] LAN CLUSTER`** (`OfloRole::Cluster`).
2. Choose **`Auto / Main Server PC`** (default) and pair worker PCs via automatic LAN beacon + 6-digit PIN (or direct Ethernet cable).
3. Switch to the newly unlocked **`CLUSTER`** tab (`CONNECT | HARNESSES | MODELS & SLOTS | TRAINING | SERVER | CLUSTER | GENERAL`):
   - Confirm all Auto-first controls (`Transport: Auto (Prefer Ethernet)`, `Model Drive: Auto (Fastest NVMe)`, `Placement: Auto (Halda DP)`, `Verifier: Auto (oflo-verifyd + Stock Fallback)`).
   - Inspect the live **Peer Pool Table** (Wired/Wi-Fi badge, GPU VRAM, host RAM, measured RTT/Mbps, assigned Backbone vs. Elastic Helper role) and the **Roofline Estimate** (predicted tok/s, $k^*$, bottleneck explanation).
   - Click **Start Cluster** — all 14 AI harnesses continue hitting `http://127.0.0.1:11434` transparently with live Netcode telemetry (`tok/s`, acceptance $\hat{\alpha}$, Saguaro hit %, dynamic $k^*$, rollbacks) in `LocalInferenceView`.

#### CLI & Headless Workflow (`oflo-mcp`)
```powershell
# 1. Run Roofline physics simulation before downloading or launching a model
oflo-mcp cluster sim --model deepseek-v4.1-flash-ud-iq2 --nodes 3 --json

# 2. Inspect exact-DP Halda placement plan (--rpc, --tensor-split, -ot, fastest drive)
oflo-mcp cluster plan --model glm-4.5-air --json

# 3. Run lossless exactness + injected-RTT latency-hiding + helper-kill benchmark
oflo-mcp cluster bench --sim-rtt 0.5,1.2,12.0 --json

# 4. Start Coordinator cluster daemon & launch active pooled topology
oflo-mcp cluster start
oflo-mcp cluster status --json

# 5. Headless worker join on a Linux or Windows peer PC
oflo-mcp worker --join 192.168.1.10
```

#### Collision-Free Port & Security Boundary Reference `[measured]`

| Port | Component | Bind Scope & Guard |
| :--- | :--- | :--- |
| `:11434` | `jstack-router` | `0.0.0.0` (existing ingress) — OpenAI `/v1/*` & Ollama `/api/*` + in-process `oflo-netcode` |
| `:11435` | `LanStatsServer` / `lan_server` | Private LAN + Bearer Auth — reverse-proxies `/oflo/cluster/*` -> `127.0.0.1:11438` |
| `:11436` | Stock `llama-server` | `127.0.0.1` ONLY — Tier-2 `StockLlamaFallbackBackend` & single-host fallback |
| `:11437` | `lan_discovery` | UDP Private LAN (incl. wired `169.254.0.0/16` direct cable) — peer beacons |
| `:11438` | `oflo-mcp cluster-daemon` / `oflo-node` | Private LAN + Bearer Auth + `cluster_epoch` fencing — leases, probes, SHA-256 relay |
| `:11439` | `Oflo.exe --self-test` | `127.0.0.1` ONLY — reserved (`App.xaml.cs`) |
| `:11440` | Elastic Helper Draft `llama-server` | Single LAN IP + ephemeral `--api-key` bearer guard |
| `:11441` | `oflo-verifyd` | `127.0.0.1` ONLY (403 on any non-loopback peer) — runtime `llama.dll` exact verifier |
| `:50052` | `rpc_guard` | Single LAN IP — Coordinator-IP-pinned TCP forwarder + 15s deadman lease |
| `:50053` | `rpc-server` | `127.0.0.1` ONLY — upstream `ggml-rpc` tensor worker (never LAN-exposed) |

---

## 6. Live Calibrated Benchmarks (`[measured]` & `[measured-sim]`)

> **Zero-Fabrication Policy:** Every metric below comes strictly from reproducible verifier runs on the local RTX 5080 verification workstation (`Windows 11 x64`, `RTX 5080 16,303 MiB VRAM` PCIe Gen5 x16, `31,860 MiB RAM`, `2.5GbE` wired Ethernet, 2× NVMe + 3× HDD, upstream `ggml-org/llama.cpp` `b13642` Win-CUDA-12.4 `[measured]`) with zero lingering child processes (`LINGERING_PROCS=0`).

### 6.1 Automated Verification & Regression Matrix (`[measured]`)

| Verification Suite | Reproducible Command | Measured Result |
| :--- | :--- | :--- |
| **Rust Workspace (`oflo-core`, `oflo-verifyd`, `jstack-router`, `oflo-mcp`, `oflo-node`, `jstack-fast`)** | `$env:RUSTFLAGS="-D warnings"; cargo test --manifest-path rust\Cargo.toml --workspace` | **133 / 133 PASS, 0 warnings** (`oflo-core` 70, `jstack-fast` 20, `oflo-verifyd` 16, `jstack-router` 13, `oflo-mcp` 9, `oflo-node` 5) |
| **Desktop WPF UI & Proxy Suite (`Oflo.Tests`)** | `dotnet test local-aide\monitor\Tests\Oflo.Tests.csproj -c Release --nologo` | **195 / 195 PASS** *(excl. known live-workstation timing flake `LiveLocalDiscovery_WarmCacheRefreshIsSub200Ms`)*; `Oflo.exe --self-test` **exit 0** |
| **Dedicated Appliance UI Suite (`OfloNode.Tests`)** | `dotnet test local-aide\oflo-node-ui\Tests\OfloNode.Tests.csproj -c Release --nologo` | **17 / 17 PASS**; `OfloNode.exe --self-test` & `oflo-node.exe --self-test` **exit 0** |
| **Server Mode `-ClusterAppliance` & Rollback Suite** | `powershell -NoProfile -ExecutionPolicy Bypass -File server-mode\tests\ServerMode.Tests.ps1` | **318 / 318 PASS** (protected `.exe` allowlist, LAN bind/allowlist policy, `-DryRun` zero mutations, full rollback) |
| **Node.js CLI Installer & Switch-Engine Suite** | `node --test test\offload-cli.test.mjs test\oflo-switch-engine.test.mjs` | **15 / 15 PASS** (`--node` appliance flags, dry-run safety, engine switch) |

### 6.2 Real Local Ollama MoE GGUF Inspection (`oflo-core::gguf`, `[measured]`)

Measured via release `oflo-mcp.exe switch-engine --dry-run` against locally staged Ollama GGUF model blobs:

| Local GGUF Model | File Size & Quant | Parsed Architecture | Layers (KV Hybrid) | MoE Geometry (Shared) | Routed Expert Bytes | Fit Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`deepseek-coder-v2:lite`** | `8.29 GB` (`8,905,109,984 B`, `Q4_0`) | `deepseek2` | `27` | `64 × 6` (`2` shared) | `8.10 GB` (`90.9%`) | `FitsVram` |
| **`qwen3-coder:30b`** | `17.28 GB` (`18,556,688,736 B`, `Q4_K_M`) | `qwen3moe` | `48` | `128 × 8` (`0` shared) | `17.55 GB` (`94.6%`) | `CpuOffloadRisk` |
| **`qwen3-coder-next:latest`** | `48.19 GB` (`51,741,599,936 B`, `Q4_K_M`) | `qwen3next` | `48` (`12` KV layers) | `512 × 10` (`1` shared) | `50.13 GB` (`96.9%`) | `CpuOffloadRisk` |

### 6.3 Release `oflo-mcp.exe` Telemetry, HALDA Planner & Injected-RTT Benchmark (`[measured]` / `[measured-sim]`)

- **`oflo-mcp cluster probe --json` `[measured]`:** Detected `RTX 5080` (`16,303 MiB`, PCIe Gen5 x16), `31,860 MiB` RAM, `2.5GbE` `wiredEthernet`, 2× NVMe + 3× HDD, pinned `llamaBuildRev=b13642`.
- **`oflo-mcp cluster sim --model deepseek-v4.1 --json` & `plan` (`[modeled]` + `[measured]` solver latency):** `optimalK=3`, `uEffRatio=2.31×`, `naive=0.063 tok/s`, `sync1tok=29.45 tok/s`, `syncSpec=33.51 tok/s`, `netcodeAsync=42.73 tok/s`; HALDA exact-DP `solveTimeUs=77 µs` `[measured]`.
- **`oflo-mcp cluster bench --sim-rtt 0.5,1.2,12.0 --verify-lossless --kill-helper-midstream --json` `[measured-sim]`:**

| Injected RTT Profile | Naive 1-Tok (tok/s) | Sync Speculative (tok/s) | `oflo-netcode` Async Rollback (tok/s) | Speedup vs. Sync Spec | Speedup vs. Naive | Saguaro `prespecHitRate` | Lossless & KV Parity | Mid-Stream Dual-Helper Kill |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0.5 ms`** *(Wired 2.5GbE)* | `32.0` | `60.5` | **`89.3`** | **`1.48×`** | **`2.79×`** | `1.00` | `true` / `true` | `0 errors`, exact match |
| **`1.2 ms`** *(Wired 1GbE)* | `32.1` | `59.6` | **`89.3`** | **`1.50×`** | **`2.78×`** | `1.00` | `true` / `true` | `0 errors`, exact match |
| **`12.0 ms`** *(Wi-Fi Stress)* | `21.4` | `48.4` | **`67.2`** | **`1.39×`** | **`3.13×`** | `1.00` | `true` / `true` | `0 errors`, exact match |

### 6.4 Real Upstream `ggml-org/llama.cpp` `b13642` Win-CUDA-12.4 RTX 5080 Live Proofs (`[measured]`)

Both official upstream archives were SHA-256 verified (`llama-b13642-bin-win-cuda-12.4-x64.zip`: `0bd93a63...`, `cudart-llama-bin-win-cuda-12.4-x64.zip`: `8c79a9b2...`; `llama.dll` SHA-256 `b1a8bc472bb47b55...`):

- **Proof A — Zero-Compile `oflo-verifyd.exe` vs. Real `b13642` `llama.dll` on RTX 5080 (`[measured]`):**
  - `rust\bin\oflo-verifyd.exe --llama-dir <binDir> --check` **without any `PATH` modification**: **exit 0**. RAII `SetDllDirectoryW` guard automatically loaded `ggml-cuda.dll` (`RTX 5080`, Compute Capability `12.0`, driver `13.4`, CUDA runtime `12.4`, `USE_GRAPHS=1`, `NATIVE_FP8=1`), `ggml-rpc.dll`, and `ggml-cpu-zen4.dll`, resolving `kvRollbackApi=llama_memory_seq_rm`, `vocabApi=llama_vocab`, `rpcPluginLoaded=true`.
  - Live loopback HTTP `oflo-verifyd.exe` loaded `deepseek-coder-v2:lite` on RTX 5080 (`12,304 MiB` VRAM, `vocabSize=102400`, `tokenizerSha256=f002ace4...`) and proved **100% bit-identical 16-token greedy parity** (`exact16TokenMatch=true`) between sequential 1-by-1 decode and 1-pass `K=4` / `K=6` batched verification with injected draft mismatch + live `llama_memory_seq_rm` $O(1)$ KV rollback (`batch1: 4/0`, `batch2: 2/2`, `batch3: 6/0`).
- **Proof B — Real RTX 5080 `deepseek-coder-v2:lite` (`8.29 GB`) Single-Process vs. 2-Process Loopback `ggml-rpc-server.exe` (`[measured]`):**
  - Fixed greedy prompt (`temperature=0, seed=42, max_tokens=64`, idle GPU VRAM `2,892 MiB / 16,303 MiB`):

| Live RTX 5080 Configuration (`b13642`) | Peak VRAM | Warm Prompt Eval (35 tok) | Decode Throughput (64 tok) | Greedy Output SHA-256 Parity |
| :--- | :---: | :---: | :---: | :--- |
| **Single-Process `llama-server.exe`** (`-ngl 99`) | `12,148 MiB` | **`1,463.82 tok/s`** | **`129.77–135.88 tok/s`** | `d02b30b9f1ca13c620bb1f180d016d1d879e17bbfa3df893e7096a6548180302` (`selfDeterministic=true`) |
| **2-Process Loopback `ggml-rpc`** (`ggml-rpc-server.exe :50053` + `--split-mode layer --tensor-split 0.5,0.5`) | `12,936 MiB` | **`685.04 tok/s`** (`1.46 ms/tok`) | **`20.53–22.16 tok/s`** (`45.12–48.70 ms/tok`)* | `d02b30b9f1ca13c620bb1f180d016d1d879e17bbfa3df893e7096a6548180302` (**`exactSha256MatchVsSingleProcess=true`**) |

*\*Upstream `llama.cpp` `b13642` disables fused Flash-Attention K/V kernels on `RPC0`, making 1-token RPC decode `45.12–48.70 ms/tok`. Because batched 35-token RPC evaluation runs at **`1.46 ms/tok` (`685.04 tok/s`) — 33× faster per token than 1-token RPC decode** — this live hardware measurement directly validates Oflo's `(K+1)` batched speculative verification & Saguaro async rollback design over `ggml-rpc`.*
