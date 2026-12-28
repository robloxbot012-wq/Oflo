# Oflo Generalized Strata C++/CUDA Engine Patchset (`b13642`)

Architecture-agnostic C++/CUDA patchset against upstream `ggml-org/llama.cpp` tag `b13642` (commit `b580dc116e822c85138c7dfcfc396ec60645cb23`).

## What Each Patch Adds

1. **`patches/0001-strata-per-device-moe-cache-and-metrics.patch`**
   - Extends `--moe-cache-mib` to accept either a single integer `N` or a comma-separated per-device MiB list `M0,M1,...` matching `--device` order (so `CUDA0,RPC0` can assign `19060,0` with zero wasted RPC0 cache).
   - Exports `llama_get_moe_cache_stats(ctx)` and Prometheus `/metrics` counters `llamacpp:moe_cache_hits_total`, `llamacpp:moe_cache_misses_total`, `llamacpp:moe_cache_cpu_misses_total`, and `llamacpp:moe_cache_evictions_total` for `jstack-router`'s single-pass closed-loop calibrator.

2. **`patches/0002-strata-cuda-mailbox-generic-moe.patch`**
   - Adds `--strata-mailbox` (`LLAMA_STRATA_MAILBOX=1`), replacing Windows WDDM `cudaLaunchHostFunc` (~115 us/layer callback latency) with a mapped page-locked zero-copy CUDA Mailbox (`~3 us` round-trip) inside `ggml_cuda_internal_host_call`.
   - Works for every MoE architecture in `llama.cpp` (DeepSeek-V4.1/V3, Qwen3/4 MoE, GLM-4.5-Air, Llama 4, Mixtral, and unseen future GGUF MoEs) without architecture allowlists.
   - Adds LFU-biased CRF decay tuning (`LLAMA_STRATA_CRF_HALF_LIFE`, defaulting to 256 tokens when `--strata-mailbox` is enabled).

## Auto-Discovery in Oflo

Drop the built `llama-server.exe` and sibling DLLs into `<engine_dir>/strata/`. Oflo's `resolve_strata_or_standard_exe()` prefers `<engine_dir>/strata/llama-server.exe` automatically, probes `--help` for `--strata-mailbox` and per-device `--moe-cache-mib`, and falls back cleanly to stock `<engine_dir>/llama-server.exe` when absent.

## Building

- **GitHub Actions CI**: Trigger `.github/workflows/build-strata-engine.yml` (`workflow_dispatch`) to produce Windows x64 CUDA 12.4 drop-in artifacts (`strata-win-cuda12.zip`) with SHA-256 checksums.
- **Local Windows CUDA Build**: Run `powershell -File engine-strata-patch/scripts/build-strata-win-cuda.ps1 -OutDir C:\Users\<user>\local-aide\engine\strata` on any machine with Visual Studio C++ Build Tools, CMake, Ninja, and CUDA Toolkit 12.4+.
