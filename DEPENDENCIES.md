# Offload (`Oflo`) Dependencies Guide

Every GitHub Release of Offload ships a self-contained Windows x64 bundle (`offload-win-x64.zip`) plus an automated dependency bootstrapper (`Install-Oflo-Dependencies.bat` / `scripts\install-dependencies.ps1`).

## 1. Included Directly Inside `offload-win-x64.zip`

Unzipping `offload-win-x64.zip` gives you all first-party Oflo binaries, CUDA fatbins, scripts, and toolkits with zero extra build steps:

| Component | Path in Archive | Purpose |
| :--- | :--- | :--- |
| **Oflo Desktop App** | `Oflo.exe`, `app.ico` | Self-contained .NET 6 Windows x64 WPF app (no .NET runtime required) |
| **Native Rust Stack** | `rust\bin\oflo-engine.exe`, `oflo-rpc.exe`, `jstack-router.exe`, `oflo-mcp.exe`, `oflo-verifyd.exe`, `jstack-fast.exe`, `oflo-bench.exe`, `jstack_graph_engine.dll` | Pure-Rust inference engine, LAN cluster RPC daemon, LAN router (`:11434`), MCP server, lossless `oflo-verifyd` verifier, and AST graph DLL |
| **Multi-Arch CUDA Fatbins** | `rust\bin\fatbins\` | Precompiled CUDA kernels (`common`, `sm120`, `sm100`, `sm8x`) for `oflo-engine` |
| **GPU Server Mode Toolkit** | `server-mode\` | Reversible Windows GPU Server Mode (`Low` / `Medium` / `Aggressive` tiers, baseline snapshot, 1-click rollback) |
| **Harness Registry & Scripts** | `harnesses.json`, `scripts\` | 14-harness auto-connector registry, startup registration, firewall helper, and dependency bootstrapper |
| **1-Click Dependency Bootstrapper** | `Install-Oflo-Dependencies.bat`, `scripts\install-dependencies.ps1` | Audits bundled binaries, installs VC++ Redist, and configures Private LAN firewall rules |

## 2. Default Runtime Dependency Check (`Install-Oflo-Dependencies.bat`)

Oflo is a pure-Rust + self-contained WPF stack — it does **not** require Ollama, `llama.cpp`, or Node.js.

Double-click **`Install-Oflo-Dependencies.bat`** (or run `scripts\install-dependencies.ps1`) after unzipping:

```powershell
# Audit bundled binaries and VC++ Redist (read-only, makes zero changes)
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\install-dependencies.ps1 -CheckOnly

# Default setup: verify bundled binaries, install VC++ Redist, register startup & Private LAN firewall rules
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\install-dependencies.ps1 -RegisterStartup
```

By default, the installer checks/configures ONLY:

1. **Bundled Oflo WPF & Rust Binaries** — verifies `Oflo.exe`, `oflo-engine.exe`, `oflo-rpc.exe`, `jstack-router.exe`, `oflo-mcp.exe`, `oflo-verifyd.exe`, `server-mode\`, and `harnesses.json`.
2. **Microsoft Visual C++ 2015–2022 Redistributable (x64)** — required by native Rust/CUDA runtime DLLs.
3. **Windows Firewall Rules (Strictly `Private` Profile — RFC1918 + Direct Ethernet `169.254/16`)** — when run as Administrator, opens inbound ports `11434/TCP`, `11435/TCP`, `11437/UDP`, `11438/TCP`, `11442/TCP`, and `50052/TCP` strictly on the Windows `Private` network profile for RFC1918 + `169.254.0.0/16` peers (zero public exposure, zero Tailscale CGNAT, zero legacy `:11440`), plus program allow rules for `Oflo.exe`, `oflo-engine.exe`, `oflo-rpc.exe`, `jstack-router.exe`, `oflo-mcp.exe`, and `oflo-verifyd.exe`.

## 3. Optional Local Training Stack (`-WithTraining`)

Python 3.12, PyTorch, and optional Unsloth acceleration are **not** installed by default. Pass `-WithTraining` only if you intend to run local LoRA / DiLoCo fine-tuning:

```powershell
# Opt-in: install Python 3.12 + isolated PyTorch LoRA training .venv
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\install-dependencies.ps1 -WithTraining

# Opt-in with Unsloth acceleration
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\install-dependencies.ps1 -WithTraining -WithUnsloth
```
