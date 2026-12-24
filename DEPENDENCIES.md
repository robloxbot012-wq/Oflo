# Offload (`Oflo`) Dependencies Guide

Every GitHub Release of Offload ships self-contained Windows x64 bundles (`offload-win-x64.zip` and `oflo-node-win-x64.zip`) plus an automated one-click dependency bootstrapper (`Install-Oflo-Dependencies.bat` / `scripts\install-dependencies.ps1`).

## 1. Included Directly Inside `offload-win-x64.zip`

Unzipping `offload-win-x64.zip` gives you all first-party Oflo binaries, scripts, and toolkits with zero extra build steps:

| Component | Path in Archive | Purpose |
| :--- | :--- | :--- |
| **Oflo Desktop App** | `Oflo.exe`, `app.ico` | Self-contained .NET 6 Windows x64 WPF app (no .NET runtime required) |
| **Native Rust Stack** | `rust\bin\oflo-mcp.exe`, `jstack-router.exe`, `jstack-fast.exe`, `oflo-verifyd.exe`, `oflo-node.exe`, `jstack_graph_engine.dll` | Pure-Rust 3-mode routing engine, LAN router (`:11434`), MCP server, lossless `oflo-verifyd` verifier, cluster daemon, and AST graph DLL |
| **GPU Server Mode Toolkit** | `server-mode\` | Reversible Windows GPU Server Mode v2.1 (`Safe` / `DedicatedAI` profiles, baseline snapshot, 1-click rollback) |
| **Engine Orchestrator** | `local-aide\engine\` | `switch-engine.mjs`, `llama-router.mjs`, `engine-config.example.json` |
| **Local-Aide Helpers** | `local-aide\scripts\`, `local-aide\path-policy.json`, `local-aide\stats.ps1` | Deterministic parsers, circuit breaker, hook guards, and telemetry helpers |
| **Full LoRA & DiLoCo Cluster Training Pipeline** | `local-aide\training-staging\` | `run-training.ps1`, `cluster_trainer.py`, `continuous_trainer.py`, `train_lora.py`, `dataset_stream.py`, `dataset_packs.py`, `status_writer.py`, `adapter_state.py`, `eval_and_promote.py`, `export_adapter.py`, `fit_control.py`, `grpo_rewards.py`, `method_runners.py`, `prepare_dataset.py`, `probe_grader.py`, `training_advisor.py`, `cleanup-storage.ps1`, `setup-venv.ps1`, `requirements-training.txt`, `config.json`, `gold.jsonl`, `training-packs.json`, `benchmarks\`, `tools\` |
| **Bundled Graphify AST Engine** | `graphify\` | Tree-sitter AST codebase knowledge graph source package (`Apache-2.0`) |
| **CLI & Harness Registry** | `bin\offload.mjs`, `harnesses.json`, `package.json`, `scripts\` | 14-harness auto-connector, Windows startup registration, and dependency bootstrapper |
| **1-Click Dependency Installer** | `Install-Oflo-Dependencies.bat`, `scripts\install-dependencies.ps1` | Audits and installs all external runtimes listed below |

## 2. Included Directly Inside `oflo-node-win-x64.zip`

| Component | Path in Archive | Purpose |
| :--- | :--- | :--- |
| **OfloNode Appliance UI** | `OfloNode.exe`, `app.ico` | Self-contained .NET 6 Windows x64 tray/status appliance |
| **Rust Cluster Daemons** | `oflo-node.exe`, `oflo-verifyd.exe` | Dedicated cluster worker daemon (`:11438` + `rpc_guard :50052`) & lossless verifier |
| **GPU Server Mode Toolkit** | `server-mode\` | Aggressive DedicatedAI tuning + 1-click desktop baseline restore |
| **Worker Training Stack** | `local-aide\training-staging\` | DiLoCo cluster worker scripts (`cluster_trainer.py`, `train_lora.py`, `run-training.ps1`, `setup-venv.ps1`, `requirements-training.txt`) |
| **1-Click Dependency Installer** | `Install-Oflo-Dependencies.bat`, `scripts\install-dependencies.ps1` | Installs external CUDA / llama.cpp / Python training dependencies |

## 3. External Runtimes Installed Automatically by `Install-Oflo-Dependencies.bat`

Because external runtimes such as PyTorch CUDA wheels (~3.5 GB), Ollama (~1 GB), and GPU-specific `llama.cpp` CUDA/Vulkan DLLs exceed static archive limits and depend on your GPU vendor, double-click **`Install-Oflo-Dependencies.bat`** (or run `scripts\install-dependencies.ps1`) after unzipping:

```powershell
# Audit what is installed vs missing (read-only, makes zero changes)
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\install-dependencies.ps1 -CheckOnly

# Install all missing dependencies automatically
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\install-dependencies.ps1 -RegisterStartup
```

It automatically detects your GPU (NVIDIA CUDA vs AMD/Intel Vulkan vs CPU) and installs:

1. **Microsoft Visual C++ 2015–2022 Redistributable (x64)** — required by PyTorch, CUDA DLLs, and `llama.cpp`
2. **Node.js LTS** — powers `offload` CLI and `switch-engine.mjs` fallback
3. **Git for Windows** — powers local repository diffs and GitHub activity telemetry
4. **Ollama** — local GGUF model catalog and fallback inference server
5. **`llama.cpp` (`llama-server.exe` + `llama.dll` + `ggml-rpc.dll` + CUDA/Vulkan runtime DLLs)** — downloaded from the latest official `ggml-org/llama.cpp` GitHub Release into `local-aide\llama-cpp\`
6. **Python 3.12 + Isolated Training & Graphify `.venv`** — creates `local-aide\training-staging\.venv` with CUDA PyTorch (`torch==2.11.0+cu128`), `transformers`, `peft`, `trl`, `accelerate`, `bitsandbytes`, `datasets`, `safetensors`, `triton-windows`, `gguf`, `psutil`, `huggingface_hub`, and bundled `graphify`
7. **Windows Firewall Rules (Subnet-Scoped `Profile Any` — RFC1918 + Direct Ethernet `169.254/16`)** — opens ports `11434/TCP`, `11435/TCP`, `11437/UDP`, `11438/TCP`, `11440/TCP`, `11442/TCP`, `29500/TCP` (Pipeline/Gloo rendezvous), and `50052/TCP` (excluding Tailscale `100.64/10` and public IPs), plus program allow rules for `oflo-mcp.exe`, `oflo-node.exe`, `Oflo.exe`, `OfloNode.exe`, and `.venv\Scripts\python.exe` when run as Administrator (`Install-Oflo-Dependencies.bat` enables `-WithUnsloth` by default)
