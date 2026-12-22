# Offload (`Oflo`)

[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)
[![Platform: Windows 10/11](https://img.shields.io/badge/Platform-Windows%2010%2F11%20x64-0078D6.svg)](#prerequisites)
[![CI](https://github.com/robloxbot012-wq/Offload/actions/workflows/ci.yml/badge.svg)](https://github.com/robloxbot012-wq/Offload/actions/workflows/ci.yml)

**Offload paid cloud LLM coding work onto your local GPU — across 14 native AI harnesses plus any OpenAI-compatible or MCP tool — on a single PC or a private LAN GPU Server + Client setup.**

Keep frontier cloud models (Anthropic Claude Pro/Max, OpenAI Codex/ChatGPT, Google Antigravity/Gemini) focused on architecture and verification while **Offload** routes high-volume code reading, repo indexing, log triage, summarization, and batch drafting to your local GPU and zero-LLM deterministic tools.

![Oflo Workflow — Live Cloud Lead, Parallel Local GPU Slots, 0-LLM Tools & Bundled Graphify](docs/screenshots/01-workflow-split-dark.png)

---

## Quick Install (1 Command on Any Windows PC)

```powershell
# Install prebuilt binaries & launch Offload in seconds (no Rust or .NET SDK required)
npx github:robloxbot012-wq/Offload

# Install directly as a LAN GPU Server or Client PC with chosen routing mode
npx github:robloxbot012-wq/Offload --role server --route medium
npx github:robloxbot012-wq/Offload --role client --route medium

# Or install CLI globally
npm install -g github:robloxbot012-wq/Offload
offload route low        # Cloud-first (only very easy / 0-LLM work local)
offload route medium     # Recommended balanced default
offload route aggressive # Max local offload (all non-hard tasks local)
```

> **Zero-dependency installer (`bin/offload.mjs`):** Fetches the prebuilt `offload-win-x64.zip` asset from the latest GitHub Release (falling back to building from source if `--from-source` is passed), initializes `oflo-config.json` without overwriting existing LAN pairing or harness config, verifies `oflo-mcp.exe --self-test`, registers startup (optional `--no-startup`), and launches `Oflo.exe`. Preview any install safely with `--dry-run`.

---

## 3-Mode Pure-Rust Routing Engine

Offload v2.0.0 replaces ad-hoc heuristic hooks with a deterministic, sub-millisecond **3-Mode Pure-Rust Routing Engine** in [`rust/oflo-core/src/routing.rs`](rust/oflo-core/src/routing.rs), enforced consistently across `jstack-fast.exe`, `oflo-mcp.exe`, `jstack-router.exe`, the WPF desktop UI (`Oflo.exe`), and the `offload route` CLI:

| Mode | Local GPU & 0-LLM Tools | Cloud Frontier Model |
| :--- | :--- | :--- |
| **`Low`** *(Cloud-First)* | 0-LLM deterministic tools (`read_smart`, `skeleton`, `repomap`, `search`, `diff`, `graphify`) & very easy tasks; never hard-blocks edits or commands | Routine, complex, and hard work |
| **`Medium`** *(Recommended Default)* | 0-LLM tools + routine large reads, log triage, boilerplate, unit tests, docs, and code reviews | Complex multi-file features, architecture, and hard debugging |
| **`Aggressive`** *(Max Offload)* | All non-hard tasks — including multi-file refactors, broad test-fix loops, and full local subagent swarms | Hard reasoning only (architecture, concurrency/race conditions, security/auth/crypto, migrations) |

- **1-Fail Automatic Cloud Escalation:** If a local GPU attempt fails (tool error, empty/malformed output, timeout, or circuit-breaker trip), `EscalationTracker` immediately records the task key (10-minute TTL) and escalates the retry straight to the cloud model — never trapping you in local retry loops (`autoEscalateOnFailure: true`, `maxLocalRetries: 1`).
- **Automatic Offline & Training Fail-Open:** Whenever the local GPU is offline, slots are unavailable, the circuit breaker is open, or PID-verified LoRA training is running, LLM offload calls automatically fail open to cloud while 0-LLM deterministic tools stay available.

![3-Mode Local Offload Routing Engine, Native Ollama Model Picker & Isolated CPU Model Pull](docs/screenshots/05-settings-models-pull-dark.png)

---

## Why Offload?

- **14 Native AI Harnesses + Universal OpenAI/MCP:** One-click auto-detect, connect, verify, and disconnect for **Antigravity**, **Claude Code**, **Codex CLI**, **Cursor**, **Windsurf**, **VS Code**, **Cline**, **Roo Code**, **OpenCode**, **Continue**, **Aider**, **Zed**, **Gemini CLI**, and **Kilo Code** — plus a universal OpenAI `/v1` endpoint and stdio MCP server for any other IDE, CLI, or custom agent.
- **Exact Monochrome Pixel-Terminal Windows App (`Oflo.exe`):** Crisp high-contrast Dark & Light desktop UI (`net6.0-windows` WPF), compact always-on-top Mini-Bar, split Tier-1 multi-chat workflow graph, live GPU/slot telemetry, routing mode switcher, and real-time session log.
- **Pure-Rust Backend (`rust/`):** The entire hot path, control plane, routing engine, and atomic engine switcher run natively in Rust with zero cloud APIs or Node runtime overhead:
  - `oflo-core` — shared Rust library powering 3-mode routing (`routing.rs`), atomic `llama-server`/Ollama engine orchestration & staging (`engine.rs`), LAN control plane & pairing (`lan_server.rs`, `lan_pairing.rs`), config/telemetry/pricing/schedule supervision
  - `oflo-mcp.exe` — fast native stdio MCP server, atomic `switch-engine` CLI, harness auto-connector, `status`, and `doctor` diagnostics
  - `jstack-router.exe` — multi-slot OpenAI + Ollama-compatible HTTP router (`:11434`) with sticky prefix-cache affinity, live mode awareness, & client-disconnect cancellation
  - `jstack-fast.exe` — sub-millisecond deterministic 3-mode PreToolUse hook guard & output compression hot path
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
- **Quick Install (`npx github:robloxbot012-wq/Offload`):**
  - [Node.js 18+](https://nodejs.org/) (`node` / `npx`) — downloads prebuilt `offload-win-x64.zip` binaries directly (no Rust or .NET SDK required)
- **Optional — Build from Source (`--from-source` or `scripts\build-oflo.ps1`):**
  - [.NET 6.0 SDK](https://dotnet.microsoft.com/download/dotnet/6.0) (`dotnet`)
  - [Rust toolchain](https://rustup.rs/) (`rustc` + `cargo`)
  - [Python 3.10+](https://www.python.org/downloads/) (`python`) — for bundled Graphify & optional local LoRA training
- **Local LLM runtime:** [Ollama](https://ollama.com/) (or `llama-server.exe`) with any local coding model (e.g., `qwen2.5-coder:14b` or larger)

---

## Build from Source (1-Command Windows Build & Launch)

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

# 7. Node.js CLI installer & switch-engine tests + npm package dry-run
node --test test\offload-cli.test.mjs test\oflo-switch-engine.test.mjs
npm pack --dry-run
```

---

## Repository Layout

| Path | Purpose |
| :--- | :--- |
| [`bin/offload.mjs`](bin/offload.mjs) | Zero-dependency cross-PC installer & controller CLI (`offload` / `oflo` / `npx`) |
| [`package.json`](package.json) | `offload-ai` npm package manifest for `npx github:robloxbot012-wq/Offload` |
| [`harnesses.json`](harnesses.json) | Declarative registry of all 14 supported AI harnesses & telemetry sources |
| [`local-aide/monitor/`](local-aide/monitor/) | Windows WPF app (`Oflo.exe`), xUnit test suite, and embedded Rust `jstack_graph_engine` |
| [`rust/`](rust/) | Pure-Rust backend workspace (`oflo-core`, `oflo-mcp`, `jstack-router`, `jstack-fast`) |
| [`local-aide/engine/`](local-aide/engine/) | Multi-slot `llama-server` / Ollama staging & router fallback utilities |
| [`local-aide/scripts/`](local-aide/scripts/) | Local MCP tools, deterministic parsers, circuit breaker, and verification harnesses |
| [`local-aide/training-staging/`](local-aide/training-staging/) | Scheduled SFT (rsLoRA) / GRPO / DPO trainer, AUTO dataset packs, fit controller & advisor |
| [`graphify/`](graphify/) | Bundled deterministic AST codebase knowledge graph (upstream Apache-2.0, enabled by default) |
| [`server-mode/`](server-mode/) | Reversible Windows GPU Server Mode optimization & rollback toolkit |
| [`scripts/`](scripts/) | Build (`build-oflo.ps1`, `build-rust.ps1`), startup registration, and safe backend reset scripts |
| [`test/`](test/) | Node.js installer CLI (`offload-cli.test.mjs`) & switch-engine tests |

---

## Contributing

Contributions are warmly welcomed — from adding a new AI harness to `harnesses.json`, to improving Rust hot-path performance, UI polish, or training recipes!

Please read [**CONTRIBUTING.md**](CONTRIBUTING.md) and our [**Code of Conduct**](CODE_OF_CONDUCT.md) before opening a pull request.

---

## License

Offload is open-source software licensed under the [**MIT License**](LICENSE).

> **Third-Party Attribution:** The bundled [`graphify/`](graphify/) directory retains its upstream **Apache License 2.0** ([`graphify/LICENSE`](graphify/LICENSE), [`graphify/NOTICE`](graphify/NOTICE)).
