# Offload (`Oflo`) Dependencies Guide

Every GitHub Release of Offload ships a self-contained Windows x64 bundle (`offload-win-x64.zip`) plus an automated one-click dependency bootstrapper (`Install-Oflo-Dependencies.bat` / `scripts\install-dependencies.ps1`).

## 1. Included Directly Inside `offload-win-x64.zip`

Unzipping `offload-win-x64.zip` gives you all first-party Oflo binaries, CUDA fatbins, scripts, and toolkits with zero extra build steps:

| Component | Path in Archive | Purpose |
| :--- | :--- | :--- |
| **Oflo Desktop App** | `Oflo.exe`, `app.ico` | Self-contained .NET 6 Windows x64 WPF app (no .NET runtime required) |
| **Native Rust Stack** | `rust\bin\oflo-engine.exe`, `oflo-rpc.exe`, `jstack-router.exe`, `oflo-mcp.exe`, `oflo-verifyd.exe`, `jstack-fast.exe`, `oflo-bench.exe`, `jstack_graph_engine.dll` | Pure-Rust inference engine, LAN cluster RPC daemon, LAN router (`:11434`), MCP server, lossless `oflo-verifyd` verifier, and AST graph DLL |
| **Multi-Arch CUDA Fatbins** | `rust\bin\fatbins\` | Precompiled CUDA kernels (`common`, `sm120`, `sm100`, `sm8x`) for `oflo-engine` |
| **GPU Server Mode Toolkit** | `server-mode\` | Reversible Windows GPU Server Mode (`Safe` / `DedicatedAI` profiles, baseline snapshot, 1-click rollback) |
| **Local-Aide Helpers** | `local-aide\engine\`, `local-aide\scripts\`, `local-aide\path-policy.json`, `local-aide\stats.ps1` | Engine config example, deterministic parsers, circuit breaker, hook guards, and telemetry helpers |
| **Full LoRA & DiLoCo Cluster Training Pipeline** | `local-aide\training-staging\` | `run-training.ps1`, `cluster_trainer.py`, `continuous_trainer.py`, `train_lora.py`, `setup-venv.ps1`, `requirements-training.txt`, and supporting trainer modules |
| **Container Training Cluster** | `training-cluster\` | Hardware-agnostic multi-PC training cluster package |
| **Bundled Graphify AST Engine** | `graphify\` | Tree-sitter AST codebase knowledge graph source package (`Apache-2.0`) |
| **CLI & Harness Registry** | `bin\offload.mjs`, `harnesses.json`, `package.json`, `scripts\` | 14-harness auto-connector, Windows startup registration, and dependency bootstrapper |
| **1-Click Dependency Installer** | `Install-Oflo-Dependencies.bat`, `scripts\install-dependencies.ps1` | Audits and installs all external runtimes listed below |

## 2. External Runtimes Installed Automatically by `Install-Oflo-Dependencies.bat`

Because external runtimes such as PyTorch CUDA wheels (~3.5 GB), Ollama (~1 GB), and GPU-specific `llama.cpp` CUDA/Vulkan DLLs exceed static archive limits and depend on your GPU vendor, double-click **`Install-Oflo-Dependencies.bat`** (or run `scripts\install-dependencies.ps1`) after unzipping:

```powershell
# Audit what is installed vs missing (read-only, makes zero changes)
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\install-dependencies.ps1 -CheckOnly

# Install all missing dependencies automatically
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\install-dependencies.ps1 -RegisterStartup
```

It automatically detects your GPU (NVIDIA CUDA vs AMD/Intel Vulkan vs CPU) and installs:

1. **Microsoft Visual C++ 2015–2022 Redistributable (x64)** — required by PyTorch, CUDA DLLs, and native Rust binaries
2. **Node.js LTS** — powers the `offload` / `npx` installer CLI
3. **Git for Windows** — powers local repository diffs and GitHub activity telemetry
4. **Ollama** — local GGUF model catalog and fallback inference server
5. **Oflo native engine (`oflo-engine.exe` + `oflo-rpc.exe` + `fatbins/`)** — bundled inference runtime; `llama.cpp` remains an optional fallback when the native engine is absent
6. **Python 3.12 + Isolated Training & Graphify `.venv`** — creates `local-aide\training-staging\.venv` with CUDA PyTorch, `transformers`, `peft`, `trl`, `accelerate`, `bitsandbytes`, `datasets`, `safetensors`, `gguf`, `huggingface_hub`, and bundled `graphify`
7. **Windows Firewall Rules (RFC1918 + Direct Ethernet `169.254/16`)** — opens the Oflo LAN/cluster ports and program allow rules when run as Administrator (`Install-Oflo-Dependencies.bat` enables `-WithUnsloth` by default)
