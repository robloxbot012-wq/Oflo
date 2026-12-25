# Offload Project Guide (On-Demand Reference)

Served on demand by `local_analyze(mode="project_guide", topic="<section>")` so root `AGENTS.md` stays strictly under 20 lines.

## build

All commands use Windows PowerShell 5.1 (never `&&` or `||`; check `$LASTEXITCODE`).

```powershell
# Pure Rust workspace tests + strict clippy
Push-Location C:\Users\Jaydon\.gemini\antigravity\scratch\Offload\rust
cargo test --workspace; if ($LASTEXITCODE -ne 0) { Pop-Location; exit $LASTEXITCODE }
cargo clippy --workspace --all-targets -- -D warnings; if ($LASTEXITCODE -ne 0) { Pop-Location; exit $LASTEXITCODE }
Pop-Location

# Release build & sync to JStack live hooks
Push-Location C:\Users\Jaydon\.gemini\antigravity\scratch\Offload\rust
cargo build --release -p jstack-fast -p oflo-mcp
Copy-Item target\release\jstack-fast.exe C:\Users\Jaydon\.gemini\antigravity\scratch\JStack\rust\bin\jstack-fast.exe -Force
Copy-Item target\release\oflo-mcp.exe C:\Users\Jaydon\.gemini\antigravity\scratch\JStack\rust\bin\oflo-mcp.exe -Force
Pop-Location

# Auto-Graphify Python tests
Push-Location C:\Users\Jaydon\.gemini\antigravity\scratch\Offload\graphify
C:\Users\Jaydon\AppData\Local\Python\pythoncore-3.14-64\python.exe -m pytest tests/test_cues_and_gidx.py tests/test_auto_overhaul.py tests/test_terse.py -q
Pop-Location
```

## architecture

- `rust/oflo-core/`: Shared Rust core library (`models.rs`, `config.rs`, `telemetry.rs`, `routing_profile.rs`, `routing_calibration.rs`, `routing.rs`, `graph_cues.rs`).
- `rust/jstack-fast/`: Sub-2ms hook runner (`runtime.rs`, `hooks.rs`, `graphify_hook.rs`) for Antigravity, Cursor, Claude Code, and Codex.
- `rust/oflo-mcp/`: MCP server (`local_analyze`, `local_execute`, `local_agent`), `agent_worker.rs`, Cluster/LAN `llm_client.rs`, honest `telemetry_emit.rs`, and CLI diagnostics (`route --explain`, `graphify-roi`, `bench`, `eval-ab`).
- `graphify/`: Python Auto-Graphify AST indexer emitting atomic `GCUE` v1 `graphify-out/cues.gidx` (1-line deterministic summaries `<=160` chars + top-5 Adamic-Adar/2-hop-PPR/MMR associative cues) and opt-in `cues-sidecar.json` enricher.
- `local-aide/` & `rust/jstack-router/` & `rust/oflo-core/src/cluster/` & `rust/oflo-node/`: AI engine, multi-node cluster, overnight training, and WPF/Node desktop UI.

## routing

- **100% Automatic Zero-Input 3-Layer Cascade:**
  1. Layer 1 (`<1 ms` Rust): 13-class multi-domain UniRoute `ModelCapabilityProfile` (coding, tool use, routine vs competition math, standard vs PhD reasoning, long context) + RouteLLM closed-form $\tau^*(x, \lambda)$ mapped onto WPF-safe `low` (`>=95%` quality), `medium` (`>=90%`), and `aggressive` (`>=85%`) modes.
  2. Layer 2 (AutoMix Verifiable Cascade): Deterministic verifier uplift + 1-fail escalation + 3-rule `OscillationDetector` (`StatePingPong`, `IdenticalErrorRepeat`, `HighPatchChurn`).
  3. Layer 3 (`routing-calibration.json`): Cross-process-locked discounted Beta-Bernoulli calibration strictly isolating 0-token transport timeouts from model capability posteriors.
- **Automatic Transport:** Cluster mode prioritizes wired Ethernet / LAN cluster host first; LAN mode prioritizes `lanHost.ip`; Standalone prioritizes loopback (`<=40 ms` parallel probe + `router-health-cache.json`). Zero extra settings.
- **Git Push Ownership:** Routine non-force `git add`/`commit`/`push`/`commit_and_push` always routes locally; force-push and destructive git stay safety-locked to Cloud.
- **Hard Cloud Floors:** `ArchitectureAndDesign`, `ConcurrencyAndSecurity`, `FrontierMathAndReasoning`, and KV-overflow (`>80%` slot KV) or offline GPU always fail open to Cloud.

## graphify

- **Auto-Graphify Preserved:** Hooks auto-refresh `graphify-out/graph.json` and atomically emit `graphify-out/cues.gidx` (`GCUE` v1) with zero LLM cost.
- **Pure-Rust Hot Path:** `jstack-fast` and `oflo-mcp` query `cues.gidx` via safe `Seek + Read` (`<2 ms` in-process, zero Python spawn, zero 48 MB `graph.json` parse).
- **Associative Cues & Summaries:** Each file record carries a `<=160`-char deterministic summary and up to 5 MMR-diverse `file:line` cues (`caller`, `callee`, `importer`, `test`, `sibling`, `concept`) with Adamic-Adar hub dampening and 2-hop PPR.
- **NetTokenGate:** Enforces `projected_saved_tokens >= injected_tokens + T_frame + margin` across all 5 surfaces with 4-tier progressive compaction (`EmitFull` -> `EmitCompact` -> `EmitMinimal` -> `Suppress`) and locked `SessionRoiLedger`.
- **Shared Cloud <-> Local Access:** `local_analyze(mode="graph_cues")` and `agent_worker.rs` in-process graph lookup tools expose Graphify cues directly to local models within KV budget.

## safety

- **Honest Token Accounting:** Routing triage, `project_guide`, `cues-enrich`, `prompt-translator`, `bench`, `eval-ab`, `self-test`, and failed/escalated runs ALWAYS record `netCloudTokensSaved = 0` (`plugin_overhead = true`).
- **Strict Fail-Open:** Offline GPU, active training, `openUntilMs > now_ms`, `free_slots == 0`, or KV overflow immediately fail open to Cloud; offline zero-LLM hints never recommend GPU tools (`read_smart` / `qwen4`).
- **Desktop & Engine Safety:** Never run concurrent `dotnet build` calls against `Oflo.csproj`; never mutate boot config or permanently disable core Windows services; keep `AGENTS.md` strictly `< 20` lines.

## evals

```powershell
# Explain a routing decision with live model/KV profile
oflo-mcp route --explain --classify '{"toolName":"read_file","filePath":"rust/oflo-core/src/routing.rs","fileLines":1482,"fileBytes":54210}'

# Inspect Graphify cue lookup and net token ROI
oflo-mcp graphify-roi --dir C:\Users\Jaydon\.gemini\antigravity\scratch\Offload --query "decide_route"

# Offline routing + real telemetry.jsonl replay + cue latency benchmark
oflo-mcp bench --repo C:\Users\Jaydon\.gemini\antigravity\scratch\Offload --telemetry C:\Users\Jaydon\local-aide\state\telemetry.jsonl

# Multi-domain top-tier lab A/B eval (SWE-bench, LiveCodeBench, BFCL, GSM8K/MATH/AIME, GPQA/MMLU-Pro, NIAH)
oflo-mcp eval-ab
oflo-mcp eval-ab --live

# 3-way Graphify benchmark (Original vs Older Auto-Graphify Fork vs New Rust Cue Graphify)
C:\Users\Jaydon\AppData\Local\Python\pythoncore-3.14-64\python.exe C:\Users\Jaydon\.gemini\antigravity\scratch\Offload\graphify\benchmarks\bench_graphify_3way.py --repo C:\Users\Jaydon\.gemini\antigravity\scratch\Offload --jstack C:\Users\Jaydon\.gemini\antigravity\scratch\JStack
```
