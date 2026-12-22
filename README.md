# Offload (`Oflo`)

[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)
[![Platform: Windows 10/11](https://img.shields.io/badge/Platform-Windows%2010%2F11%20x64-0078D6.svg)](#prerequisites)
[![CI](https://github.com/robloxbot012-wq/Offload/actions/workflows/ci.yml/badge.svg)](https://github.com/robloxbot012-wq/Offload/actions/workflows/ci.yml)

**Offload paid cloud LLM coding work onto your local GPU — across 14 native AI harnesses plus any OpenAI-compatible or MCP tool — on a single PC or a private LAN GPU Server + Client setup.**

Keep frontier cloud models (Anthropic Claude Pro/Max, OpenAI Codex/ChatGPT, Google Antigravity/Gemini) focused on architecture and verification while **Offload** routes high-volume code reading, repo indexing, log triage, summarization, and batch drafting to your local GPU and zero-LLM deterministic tools.

![Oflo Workflow — Live Cloud Lead, Parallel Local GPU Slots, 0-LLM Tools & Bundled Graphify](docs/screenshots/01-workflow-split-dark.png)

---

## Why Offload?

- **14 Native AI Harnesses + Universal OpenAI/MCP:** One-click auto-detect, connect, verify, and disconnect for **Antigravity**, **Claude Code**, **Codex CLI**, **Cursor**, **Windsurf**, **VS Code**, **Cline**, **Roo Code**, **OpenCode**, **Continue**, **Aider**, **Zed**, **Gemini CLI**, and **Kilo Code** — plus a universal OpenAI `/v1` endpoint and stdio MCP server for any other IDE, CLI, or custom agent.
- **Exact Monochrome Pixel-Terminal Windows App (`Oflo.exe`):** Crisp high-contrast Dark & Light desktop UI (`net6.0-windows` WPF), compact always-on-top Mini-Bar, split Tier-1 multi-chat workflow graph, live GPU/slot telemetry, and real-time session log.
- **Native Rust Hot Path:** Zero-overhead Rust binaries powering the runtime:
  - `oflo-mcp.exe` — fast native stdio MCP server for local offloading tools
  - `jstack-router.exe` — multi-slot OpenAI + Ollama-compatible HTTP router with sticky prefix-cache affinity & client-disconnect cancellation
  - `jstack-fast.exe` — sub-millisecond deterministic pre-read/write/command guard & compression hot path
  - `jstack_graph_engine.dll` — embedded native Rust Graphify LOD layout & incremental telemetry engine
- **Bundled Graphify AST Codebase Indexing (Default On):** Ships with deterministic tree-sitter AST graph indexing (`graphify/`) enabled by default so agents query codebase structure instead of burning cloud context re-reading full files.
- **Dedicated Training Schedule Window:** Run unattended local LoRA continual training during an exact local time window (same-day like `08:00–12:00` or overnight like `22:00–06:00`), automatically pause if an active harness query arrives, select **`AUTO`** dataset packs, and train with **SFT (rsLoRA)**, **RL (GRPO)**, or **Preference (DPO)** — then restore inference automatically when the window ends.
- **Future-Proof Delegated-Task USD Savings:** Combines exact harness transcript telemetry with LiteLLM pricing catalogs to track real cloud API equivalent spend and exact delegated local offload savings per tool and per model.
- **Reversible Windows GPU Server Mode (`server-mode/`):** Zero-dependency PowerShell toolkit with live `Safe` (0-reboot) and `DedicatedAI` (1-reboot) optimization profiles backed by a write-once immutable baseline snapshot and 1-command rollback.
- **Strict RFC1918 Private LAN Pairing:** Pairs a dedicated LAN GPU Server PC with Client PCs over local private networks (`127.0.0.0/8`, `10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`) while rejecting public internet IPs and CGNAT/overlay ranges on mutating endpoints.

---

## Screenshots

### 14 Native Harnesses & Universal OpenAI/MCP Auto-Connect
![AI Harness Auto-Connect — 14 Supported Tools and Universal MCP/OpenAI API](docs/screenshots/04-settings-harnesses-dark.png)

### Dedicated Training Schedule Window & Auto Dataset Packs (SFT / GRPO / DPO)
![Dedicated Training Schedule Window — Same-Day or Overnight with AUTO Dataset Packs](docs/screenshots/06b-settings-training-dark.png)

### Cloud AI Usage & Exact Delegated Offload USD Savings
![Cloud AI Usage — Per-Harness Token Breakdown and Equivalent API Value](docs/screenshots/08-cloud-harnesses-dark.png)

<details>
<summary>More screenshots (Light Theme, Full Training Dashboard, Private LAN Connect, GitHub Activity)</summary>

| Light Theme Workflow | Training Dashboard |
| :---: | :---: |
| ![Workflow Light Mode](docs/screenshots/11-workflow-split-light.png) | ![Training Dashboard Dark Mode](docs/screenshots/02-training-dark.png) |

| Private LAN Connect | GitHub Activity |
| :---: | :---: |
| ![Settings Connect LAN Pairing](docs/screenshots/03-settings-connect-dark.png) | ![GitHub Signed-In Activity](docs/screenshots/09-github-signedin-dark.png) |

</details>

---

## Supported AI Harnesses

All 14 built-in harnesses are declaratively defined in [`harnesses.json`](harnesses.json):

| Harness | Badge | Category | Integration | Cloud Usage Telemetry |
| :--- | :---: | :--- | :--- | :--- |
| **Antigravity** | `AG` | IDE | Full MCP + Hooks | Exact (`transcript.jsonl`) |
| **Cursor** | `CR` | IDE | Full MCP + OpenAI API | Exact (`state.vscdb`) |
| **Claude Code** | `CC` | CLI | Full MCP + Hooks | Exact (project JSONL) |
| **Codex CLI** | `CX` | CLI | Full MCP (TOML) + OpenAI API | Exact (session JSONL) |
| **VS Code** | `VS` | IDE | MCP (`mcp.json`) + OpenAI API | Estimated (chat sessions) |
| **Windsurf** | `WS` | IDE | MCP + OpenAI API | Local offload exact |
| **Cline** | `CL` | Extension | MCP + OpenAI API | Exact (task logs) |
| **Roo Code** | `RC` | Extension | MCP + OpenAI API | Exact (task logs) |
| **OpenCode** | `OC` | CLI | MCP + OpenAI Provider | Exact (message records) |
| **Continue** | `CN` | Extension | YAML OpenAI + MCP | Estimated (sessions) |
| **Aider** | `AD` | CLI | YAML OpenAI API | Exact (`.aider.analytics.jsonl`) |
| **Zed** | `ZD` | IDE | Context Server (JSONC) + OpenAI API | Estimated (`threads.db`) |
| **Gemini CLI** | `GM` | CLI | MCP (`settings.json`) | Exact (session JSON) |
| **Kilo Code** | `KC` | Extension | MCP + OpenAI API | Exact (task logs) |

Need another IDE or agent? Point it at `http://<host>:11434/v1` (OpenAI-compatible) or wire `oflo-mcp.exe` via stdio MCP — or add a declarative entry to [`harnesses.json`](harnesses.json) (see [CONTRIBUTING.md](CONTRIBUTING.md)).

---

## Prerequisites

- **OS:** Windows 10 or Windows 11 (x64)
- **Build toolchains:**
  - [.NET 6.0 SDK](https://dotnet.microsoft.com/download/dotnet/6.0) (`dotnet`)
  - [Rust toolchain](https://rustup.rs/) (`rustc` + `cargo`)
  - [Python 3.10+](https://www.python.org/downloads/) (`python`) — for bundled Graphify & optional local LoRA training
  - [Node.js 18+](https://nodejs.org/) (`node`) — for engine switching & fallback MCP scripts
- **Local LLM runtime:** [Ollama](https://ollama.com/) (or `llama-server.exe`) with any local coding model (e.g., `qwen2.5-coder:14b` or larger)

---

## Quick Start (1-Command Windows Build & Launch)

```powershell
git clone https://github.com/robloxbot012-wq/Offload.git
cd Offload

# Builds Rust binaries + embedded jstack_graph_engine.dll, publishes single-file Oflo.exe,
# runs isolated --self-test checks, deploys to dist\Oflo.exe, and launches Oflo:
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build-oflo.ps1
```

Useful build flags:
- `-StageOnly` — builds and runs isolated `Oflo.exe --self-test` and `oflo-mcp.exe --self-test` into `dist-stage\` without replacing or launching `dist\Oflo.exe`.
- `-SkipStartupRegistration` — skips adding `Oflo.exe --minimized` to `HKCU\...\Run`.
- `-SkipRustBuild` — reuses an already-built `rust\bin\` and `jstack_graph_engine.dll`.

### Optional: Reversible GPU Server Mode (Dedicated GPU PC)

```powershell
# Preview changes without mutating anything:
powershell -NoProfile -ExecutionPolicy Bypass -File server-mode\server-mode.ps1 -Action Apply -Profile Safe -DryRun

# Apply live 0-reboot Safe profile (Run PowerShell as Administrator):
powershell -NoProfile -ExecutionPolicy Bypass -File server-mode\server-mode.ps1 -Action Apply -Profile Safe

# 1-command rollback to your exact original desktop baseline:
powershell -NoProfile -ExecutionPolicy Bypass -File server-mode\restore-server-mode.ps1
```

See [`server-mode/README.md`](server-mode/README.md) for `DedicatedAI` profile options, health checks, and safety guarantees.

---

## Verification & Test Suites

Run all test suites locally on Windows PowerShell 5.1 (note: build the native Rust graph engine DLL first so the .NET native-interop tests exercise the real `jstack_graph_engine.dll`):

```powershell
# 1. Build native Rust graph engine DLL
cargo build --release --manifest-path local-aide\monitor\rust-engine\Cargo.toml

# 2. .NET 6 WPF & service test suite
dotnet test local-aide\monitor\Tests\Oflo.Tests.csproj -c Release --nologo

# 3. Rust workspace tests (oflo-core, oflo-mcp, jstack-router, jstack-fast) with zero warnings
$env:RUSTFLAGS = "-D warnings"
cargo test --manifest-path rust\Cargo.toml

# 4. Native Rust graph engine tests
cargo test --manifest-path local-aide\monitor\rust-engine\Cargo.toml

# 5. Python training-staging unit tests (schedule window, AUTO packs, fit control, advisor)
python -m unittest discover -s local-aide\training-staging\tests -p "test_*.py"

# 6. PowerShell 5.1 Server Mode AST, unit, dry-run & rollback tests
powershell -NoProfile -ExecutionPolicy Bypass -File server-mode\tests\ServerMode.Tests.ps1

# 7. Node.js switch-engine staging & capability gating tests
node --test test\oflo-switch-engine.test.mjs
```

---

## Repository Layout

| Path | Purpose |
| :--- | :--- |
| [`harnesses.json`](harnesses.json) | Declarative registry of all 14 supported AI harnesses & telemetry sources |
| [`local-aide/monitor/`](local-aide/monitor/) | Windows WPF app (`Oflo.exe`), xUnit test suite, and embedded Rust `jstack_graph_engine` |
| [`rust/`](rust/) | Native Rust workspace (`oflo-core`, `oflo-mcp`, `jstack-router`, `jstack-fast`) |
| [`local-aide/engine/`](local-aide/engine/) | Multi-slot `llama-server` / Ollama atomic switcher & router fallback |
| [`local-aide/scripts/`](local-aide/scripts/) | Local MCP tools, deterministic parsers, circuit breaker, and verification harnesses |
| [`local-aide/training-staging/`](local-aide/training-staging/) | Scheduled SFT (rsLoRA) / GRPO / DPO trainer, AUTO dataset packs, fit controller & advisor |
| [`graphify/`](graphify/) | Bundled deterministic AST codebase knowledge graph (upstream Apache-2.0, enabled by default) |
| [`server-mode/`](server-mode/) | Reversible Windows GPU Server Mode optimization & rollback toolkit |
| [`scripts/`](scripts/) | Build (`build-oflo.ps1`, `build-rust.ps1`), startup registration, and safe backend reset scripts |
| [`test/`](test/) | Shared Node.js switch-engine tests and training advisor fixtures |

---

## Contributing

Contributions are warmly welcomed — from adding a new AI harness to `harnesses.json`, to improving Rust hot-path performance, UI polish, or training recipes!

Please read [**CONTRIBUTING.md**](CONTRIBUTING.md) and our [**Code of Conduct**](CODE_OF_CONDUCT.md) before opening a pull request.

---

## License

Offload is open-source software licensed under the [**MIT License**](LICENSE).

> **Third-Party Attribution:** The bundled [`graphify/`](graphify/) directory retains its upstream **Apache License 2.0** ([`graphify/LICENSE`](graphify/LICENSE), [`graphify/NOTICE`](graphify/NOTICE)).
