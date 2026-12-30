# Oflo v8 Clean-Slate Blackwell Inference Engine — Final Benchmark & Verification Report

**Branch:** `feat/v8-oflo-engine` (50-subagent Wave 1–5 program)  
**Hardware:** AMD Ryzen 7 9800X3D (8C/16T Zen 5 AVX-512, 32 GiB DDR5), NVIDIA GeForce RTX 5080 (16 GiB GDDR7, `sm_120a`, driver `621.47`, Windows 11 WDDM), WD Black SN850X NVMe (`IoRing` DirectIO)  
**Primary Benchmark Model:** `Qwen4-35B-A3B` (`qwen4exp`, 32.03 GB across 2 shards, 912 tensors: 30 Gated DeltaNet SSM + 10 GQA Attention + 40x 256E top-8 MoE + 4-stream Hyper-Connections + 11.52 GB Shard-1 `IQ4_NL` PLE + `blk.40` MTP, 248,320 vocab)  
**GPU State (Idle RTX 5080 Capture):** `1%` util, `14,566 MiB` free before (`19.6 W`) → `1%` util, `14,535 MiB` free after (`wddm_nonlocal_delta_mib = 0.0 MiB` across every run)

---

## 1. Executive Headline: Oflo v8 vs Pinned `llama.cpp` `b13642` & Oflo v7 Strata

All Oflo v8 runs below were captured live on RTX 5080 with `OFLO_REQUIRE_CUDA_KERNELS=1` via `oflo-bench --mode suite --prefill-lens 512,2048 --max-tokens 128 --warmup 1 --iters 3`, achieving **`0.0 MiB` DXGI WDDM non-local spill** and **`0/48` greedy token divergence** across `m=1`, `MTP k=1`, and `MTP k=2`.

### 1.1 Side-by-Side Speedup Matrix (`oflo-engine v8 m=1` Default vs All 5 Pinned Baselines)

| Engine / Baseline Capture | Warm Load | `pp512` (tok/s) | `pp2048` (tok/s) | Cold 2K TTFT | Warm 2K TTFT | `tg128` (tok/s) | `tg256` (tok/s) | WDDM Shared Spill |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`oflo-engine v8` (`m=1`, default)** | **2,196.3 ms** | **1,052.98** | **2,769.71** | **739.4 ms** | **24.17 ms** | **96.33** | **93.30** | **0.0 MiB** |
| **`oflo-engine v8` (`MTP k=1`)** | **3,293.8 ms** | **1,010.43** | **2,325.41** | **880.7 ms** | **23.53 ms** | **92.52** | **88.83** | **0.0 MiB** |
| **`oflo-engine v8` (`MTP k=2`, adaptive)** | **3,365.3 ms** | **1,002.22** | **2,273.29** | **900.9 ms** | **23.79 ms** | **78.09** | **85.66** | **0.0 MiB** |
| `baseline_b13642_idle.json` — `stock_b13642` (f16 KV) | 15,855.9 ms (**7.22x**) | 213.68 (**4.93x**) | 273.98 (**10.11x**) | 7,608.5 ms (**10.29x**) | 1,360.5 ms (**56.29x**) | 12.46 (**7.73x**) | 11.58 (**8.06x**) | 104.0 MiB |
| `baseline_b13642_idle.json` — `stock_b13642_q8kv` | 7,100.4 ms (**3.23x**) | 268.25 (**3.93x**) | 525.80 (**5.27x**) | 3,968.6 ms (**5.37x**) | 1,001.4 ms (**41.44x**) | 18.84 (**5.11x**) | 20.54 (**4.54x**) | 104.0 MiB |
| `baseline_b13642_idle.json` — `v7_strata` | 8,118.2 ms (**3.70x**) | 256.10 (**4.11x**) | 460.37 (**6.02x**) | 4,523.5 ms (**6.12x**) | 1,846.6 ms (**76.41x**) | 22.19 (**4.34x**) | 29.05 (**3.21x**) | 104.0 MiB |
| `baseline_b13642.json` — `stock_b13642` (shared GPU) | 11,681.9 ms (**5.32x**) | 239.91 (**4.39x**) | 449.32 (**6.16x**) | 4,629.5 ms (**6.26x**) | 987.3 ms (**40.85x**) | 14.22 (**6.78x**) | 20.46 (**4.56x**) | 104.0 MiB |
| `baseline_b13642.json` — `v7_strata` (shared GPU) | 12,177.9 ms (**5.54x**) | 322.88 (**3.26x**) | 305.05 (**9.08x**) | 6,779.4 ms (**9.17x**) | 923.2 ms (**38.20x**) | 23.53 (**4.09x**) | 19.90 (**4.69x**) | 104.0 MiB |

*Speedup ratios shown in parentheses compare `oflo-engine v8 (m=1)` against each baseline row.*

### 1.2 Detailed Per-Workload Latency & Throughput (`oflo-engine v8 m=1` Idle RTX 5080)

| Workload | Tokens | Median Latency | p95 Latency | Median Throughput |
|---|---:|---:|---:|---:|
| Model Startup (`OfloEngine::load_from_gguf`) | 912 tensors / 32.03 GB | **2,196.3 ms** (`2.20 s`) | — | Parallel mmap + static GPU preload |
| `WarmStartupLoader` (cached `.oflo-bw` warm path) | 912 tensors / 32.03 GB | **318.6 ms** (`0.319 s`) | — | `0.483 ms` fast shard fingerprint |
| `pp512` (1-sweep GPU-resident prefill) | 512 | **486.24 ms** | 503.68 ms | **1,052.98 tok/s** |
| `pp2048` (1-sweep GPU-resident prefill) | 2,048 | **739.43 ms** | 757.75 ms | **2,769.71 tok/s** |
| `warm_pp2048` (CoW 30L SSM + Paged KV prefix hit) | 1 suffix | **24.17 ms** | 27.09 ms | **41.38 tok/s** |
| `tg128` (full-layer CUDA Graph decode) | 128 | **1,318.32 ms** | 2,165.20 ms | **96.33 tok/s** |
| `tg256` (full-layer CUDA Graph decode) | 256 | **2,733.05 ms** | 3,059.58 ms | **93.30 tok/s** |

### 1.3 Speculative `blk.40` MTP & Zero-VRAM N-Gram Behavior (`MTP k=1`, `MTP k=2`)

- **Real-Prompt Greedy Burst Speedups (`baseline_b13642.json` 16-token prompts on RTX 5080):**
  - `p2_rust_dot_f32`: `MTP k=1 = 153.1 ms` (**104.5 tok/s**), `MTP k=2 = 130.4 ms` (**122.7 tok/s**), `0/16` divergence.
  - `p3_paged_kv`: `MTP k=2 = 193.4 ms` (**82.7 tok/s**), `0/16` divergence.
- **High Acceptance on `blk.40` 4-Stream Per-Stream Fusion (`[enorm(embed), hnorm(H_s)] -> eh_proj`):**
  - Warmup acceptance `alpha = 1.000` (`2.00 tok/step`); sustained `tg128` `alpha = 0.703` (`1.70 tok/step`); `tg256` `alpha = 0.740` (`1.74 tok/step`) with zero-VRAM N-gram hits cooperating seamlessly (`ngram=3`); graphed 3-graph `MtpBlk40GraphSet` with 256/256 `blk.40` VRAM priority reaches **`1.00 ms/tok` draft latency** and **`23.53 ms` warm 2K TTFT**.
- **Constrained-VRAM vs Idle-VRAM Advantage:** Under tight desktop VRAM (`~8.5 GiB` MoE pool, `128` slots/layer), `MTP k=1` beats `m=1` (`66.21` vs `62.45 tok/s` on `tg128`; `60.84` vs `58.10 tok/s` on `tg256`; `68.01` vs `65.65 tok/s` on Wave 4 idle `tg256`). Under fully idle VRAM (`14.5 GiB` free), full-layer `m=1` CUDA Graphs hit **`96.33 tok/s`** while `MTP k=1` hits **`92.52 tok/s`** (both **> 4.1x–7.7x** faster than `stock_b13642` and `v7_strata`, and `OFLO_MTP_DRAFT_TOKENS=0` remains the rock-solid default).

---

## 2. Live HTTP `/v1/chat/completions` SSE TTFT & Loopback 2-Stage `oflo-rpc` (`OFRP`)

### 2.1 Live HTTP Server End-to-End Verification (`oflo-bench --mode http-ttft` & Integrated Suite)

| Probe Mode | `/health` (200) | Dual `/metrics` (`oflo:*` + `llamacpp:*`) | Cold Request TTFT | Warm Request TTFT | Warm E2E Wall (16 tok) | E2E HTTP tok/s | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| Integrated inside `--mode suite` (warm slabs) | `true` | `true` | **809.77 ms** | **445.40 ms** | 445.44 ms | 35.92 tok/s | **PASS** |
| Standalone `--mode http-ttft` (cold NVMe start) | `true` | `true` | 3,629.18 ms | **375.25 ms** | 375.28 ms | **42.64 tok/s** | **PASS** |

- Standalone `http_server` micro-benchmarks (`W5-S06`): zero-alloc SSE chunk framing **`0.021 us/tok`** (`46.6M tok/s` cap), live 2,500-token SSE burst **`1.54M tok/s`**, lock-free Prometheus `/metrics` scrape **`0.743 us`**.
- Embedded `jstack-router` zero-hop bridge (`W5-S03`): **`0.258 us/tok`** end-to-end streaming dispatch (`0.030 us/tok` slab framing, `0.025 us/read` wait-free telemetry).

### 2.2 Loopback 2-Stage `oflo-rpc` (`OFRP`) Cluster Benchmark & Parity

| Metric | Measured Result |
|---|---|
| Split topology (`oflo-bench --mode suite` / `--mode rpc-bench`) | Stage 0 local `0..20` + Stage 1 loopback `oflo-rpc` `20..40` (`stream_width = 8,192`) |
| Exact `F32` 2-stage parity vs single-process | **`0` greedy divergences**, **`max_l_inf = 0.0`**, **`min_cosine = 1.0`** |
| Integrated 2-stage `OFRP` `Fp16` Stage-1 hop (incl. 20L reference stage) | **`4.38 ms` median** (`4.49 ms` p95); full 2-stage **`11.76 ms` median** (**`85.05 tok/s`**) |
| Pure `OFRP` pinned wire framing (`W5-S01`, `m=1, h=2048`) | `Fp16 = 0.152 us`, `Bf16 = 0.187 us`, `F32 = 0.072 us`, `Fp8E4M3 = 3.268 us` (`< 10 us` budget) |
| Pure 2-stage pinned loopback transport RTT (`W5-S02`, `VirtualLock` `os_pinned=true`) | `m=1`: **`48.3 us` p50** (`~24.1 us/hop`); `m=4`: **`84.6 us` p50** (`~42.3 us/hop`) — **35x under `850 us` `EthernetDirect` budget** |

---

## 3. Lossless Determinism, Zero-Spill WDDM & Zero-DLL Purity Proof

| Verification Gate | Requirement | Verified Measurement | Verdict |
|---|---|---|---|
| **Gate 1 — PE & Clean-PATH Purity** | `0` `llama*`, `ggml*`, `cudart*`, `cublas*`, `mtmd*` imports across all 5 binaries | `scripts/swarm-bench-gate.ps1 -Mode purity`: **5/5 PASS** (`oflo-engine.exe`, `oflo-rpc.exe`, `oflo-bench.exe`, `oflo-verifyd.exe`, `jstack-router.exe`), **0 forbidden DLLs** (regular + delay-load); `engine-strata-patch/`, `.github/workflows/build-strata-engine.yml`, `oflo-verifyd/src/ffi.rs` cleanly retired (`0` remaining refs) | **PASS** |
| **Gate 1b — `sm120` SASS Safety** | `0` datacenter `tcgen05`/`TMEM` instructions in `sm_120` fatbins | 19/19 AOT fatbins built (`0` NVCC warnings), **`TOTAL_SM120_TMEM_HITS = 0`** across all 8 `sm120` fatbins | **PASS** |
| **Gate 2 — `0 ULP` Repack** | `OfloTile128` byte-exact round-trip & `0 ULP` dequant parity | `oflo-bw` `--test-threads=1`: **29/29 PASS** | **PASS** |
| **Gate 3 — Deterministic Lossless Parity** | `0/48` greedy divergences (`m=1`, `MTP k=1`, `MTP k=2`) | Live RTX 5080 `live_rtx5080_qwen4_mtp_exact_parity_against_baseline_and_m1`: **`0/48` div** across `m=1`, `k=1`, and `k=2` vs both `m=1` & `baseline_b13642.json`, `wddm_spill_bytes = 0` | **PASS** |
| **Gate 4 — Hybrid Split & RPC Parity** | `100%/60%/20%` VRAM/RAM split `<= 1e-4`; 2-stage RPC `0` div | `hybrid-det`: `0` div, `max_l_inf = 3.05e-5`, `min_cos = 0.999999999995`; `rpc-parity`: `0` div, `max_l_inf = 0.0`, `min_cos = 1.0` | **PASS** |
| **Gate 5 — DXGI WDDM Zero Spill** | `wddm_nonlocal_delta_mib == 0.0` | **`0.0 MiB`** across `m=1`, `MTP k=1`, `MTP k=2`, and live parity runs (vs `104 MiB` shared VRAM spill in `b13642` / `v7_strata`) | **PASS** |

---

## 4. Complete 50-Subagent Progression (`benchmarks/decisions.tsv` Wave 1 → Wave 5)

| Wave | Subagent Slices | Commit | Decode (`tg128`, tok/s) | Prefill (`pp2048`, tok/s) | Cold 2K TTFT | Warm 2K TTFT | Hybrid Split `L_inf` | WDDM Spill | Key Architectural Breakthroughs |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **Baseline** | `stock_b13642` (idle f16 / q8kv) | — | 12.46 / 18.84 | 273.98 / 525.80 | 7,608.5 / 3,968.6 ms | 1,360.5 / 1,001.4 ms | — | 104.0 MiB | Stock `llama.cpp` `b13642` `--cpu-moe` |
| **Baseline** | `v7_strata` (idle) | — | 22.19 | 460.37 | 4,523.5 ms | 1,846.6 ms | — | 104.0 MiB | Legacy C++ patchset + `llama.dll` |
| **Pre-W1** | Phase 1–2 MVP bring-up | — | 3.74 | 8.30 | 246,601.8 ms | — | `4.0e-5` | 0.0 MiB | Clean-slate Rust + initial CUDA kernels |
| **Wave 1** | `W1-S01..S10` + `W1-ENG` (11 slices, `KEEP`) | `a10c9df` | 17.56 (**4.70x**) | 124.29 (**14.97x**) | 16,477.7 ms | — | `4.0e-5` | 0.0 MiB | `OfloTile128` `sm_120a` GEMV/MMA, FlashAttn-2, DeltaNet WY, CUDA Graphs, `CudaMailbox` |
| **Wave 2** | `W2-S01..S10` (10 slices, `KEEP`) | `cffc84f` | 46.93 (**2.67x**) | 1,077.88 (**8.67x**) | 1,900.0 ms | — | `3.9e-5` | 0.0 MiB | Win11 `IoRing` DirectIO (`7.35 GB/s`), pinned H2D (`52.85 GB/s`), Zen 5 AVX-512 `SpinPool`, DXGI tight-pack WDDM guard |
| **Wave 3** | `W3-S01..S10` (10 slices, `KEEP`) | `9b011a0` | 45.96 | 1,738.79 (**1.61x**) | 1,177.8 ms | — | `2.2e-5` | 0.0 MiB | Router-first `CudaMailbox`, grouped `sm_120` MoE, entropy-weighted LFU-CRF cache, GPU-resident `blk.1` PLE (`0.0 ms` exposed) |
| **Wave 4** | `W4-S01..S10` (10 slices, `KEEP`) | `5678e71` | 73.20 (**1.59x**) | 2,073.87 (**1.19x**) | 987.5 ms | 31.51 ms | `3.1e-5` | 0.0 MiB | Batched `M=1..8` full-layer CUDA Graphs, graphed `blk.40` MTP (`0/48` div), O(1) GPU CoW SSM snaps, AVX-512 `3.82 us` 248K sampler, `157x` MLA/CSA2, zero-copy `oflo-verifyd` |
| **Wave 5** | `W5-S01..S10` (10 slices, Final Release) | *HEAD* | **96.33** (**1.32x** vs W4, **7.73x** vs `b13642`) | **2,769.71** (**1.34x** vs W4, **10.11x** vs `b13642`) | **739.4 ms** | **24.17 ms** (**23.53 ms** MTP) | **`3.1e-5`** | **0.0 MiB** | `0.15 us` `OFRP` framing, `24.1 us` pinned RPC hop, `0.26 us/tok` embedded router, `0.33%` MAE roofline, `32.7 us` 4K BPE (`53.7x`), `0.021 us/tok` SSE, `319 ms` warm startup (`0.48 ms` fp), Saguaro v8 + `ffi.rs`/`engine-strata-patch` retired |

### Wave 5 Component Micro-Benchmark Highlights (`W5-S01` .. `W5-S10`)

- **`W5-S01` (`oflo-rpc` protocol/client):** `Fp16` framing **`0.152 us`**, `Bf16` **`0.187 us`**, pipelined `m=2` loopback **`15.2 us/microbatch`**, `27/27` tests PASS.
- **`W5-S02` (`oflo-rpc` server/daemon):** OS-pinned `VirtualLock` 2-stage loopback RTT **`48.3 us` p50** (`~24.1 us/hop`), `0` forbidden DLLs, `27/27` tests PASS.
- **`W5-S03` (`jstack-router` embedded bridge):** **`0.258 us/tok`** streaming dispatch, **`0.030 us/tok`** slab SSE framing, **`0.025 us/read`** lock-free telemetry, `53/53` tests PASS.
- **`W5-S04` (`oflo-core` Blackwell roofline/solver):** RTX 5080 `Qwen4-35B-A3B` forecast accuracy **`0.33%` decode MAE**, **`4.72%` prefill MAE**, **`2.02%` warm TTFT MAE**, `279/279` tests PASS.
- **`W5-S05` (`oflo-gguf` BPE tokenizer):** `4K` coding prompt **`0.033 ms` (`32.7 us`, 53.7x faster)**, `16K` **`0.110 ms`**, zero-alloc streaming UTF-8 detokenizer **`7.6 ns/tok`**, `100%` bit-exact token parity on `p1`/`p2`/`p3`, `9/9` tests PASS.
- **`W5-S06` (`oflo-engine` HTTP server):** **`0.021 us/tok`** SSE framing, **`1.54M tok/s`** live SSE burst, **`0.743 us`** `/metrics` scrape, `9/9` tests PASS.
- **`W5-S07` (`oflo-engine`/`oflo-gguf` warm startup):** **`0.483 ms`** boundary-block shard fingerprint, **`318.6 ms`** (`0.319 s`) end-to-end warm startup on 32.03 GB `Qwen4-35B-A3B`, `17/17` tests PASS.
- **`W5-S08` (`oflo-core` Saguaro v8 + `oflo-verifyd` cutover):** `>= 90%` `PreSpecCache` hit rate at 14 ms/step, **`oflo-verifyd/src/ffi.rs` deleted** (`0` `llama.dll` refs, all 9 Axum routes intact), `17/17` verifyd + `12/12` netcode tests PASS.
- **`W5-S09` (CI/purity hardening & legacy retirement):** Deleted `engine-strata-patch/` & `.github/workflows/build-strata-engine.yml`, hardened 5-binary PE/ELF purity gates (**5/5 PASS**), non-Rust stacks green (`22/22` Node, `381/381` PS, `319/319` .NET).
- **`W5-S10` (`oflo-bench` + `benchmarks/v8_report.md`):** Added `load_ms`, `--mode rpc-bench` + integrated loopback 2-stage `oflo-rpc` benchmark, `--mode http-ttft` + integrated live `/v1/chat/completions` SSE TTFT probe, automatic side-by-side speedup matrix against `baseline_b13642.json` & `baseline_b13642_idle.json`, and this full verified v8 release report (`3/3` `oflo-bench` tests PASS).
