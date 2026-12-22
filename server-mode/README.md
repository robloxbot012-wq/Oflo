# local-aide-server (`JStack/server-mode`)

**Zero-dependency Windows 10/11 Server Mode Toolkit: maximize local AI inference throughput (`tok/s`) and VRAM/RAM capacity with 100% reversible rollback.**

> **Part of the JStack AI Stack:**
> 1. **`server-mode/` ([local-aide-server](https://github.com/robloxbot012-wq/local-aide-server))** *(this toolkit)* — Reversible Windows OS, power, service, Defender exclusion, memory/VBS, and VRAM optimization + health & benchmark CLIs
> 2. **`local-aide/`** — 5-slot native C++ `llama-server` engine, async router, MCP tools, and single-tray WPF Monitor (`LocalAideMonitor`)
> 3. **`skills/`, `rules/`, `agents/`, `prompt-translator/`** — Unified skills and rules for Cursor & Antigravity
> 4. **`graphify/`** — Deterministic AST codebase knowledge graph

## Optimization Profiles

| Profile | Reboot? | What It Optimizes |
|---|---|---|
| **`Safe`** | **0 reboots (live)** | Clones & activates a dedicated `"JStack Server Mode"` power scheme (zero AC sleep/hibernate/disk spindown, `VIDEOIDLE=600`, PCIe ASPM off, USB suspend off, 0% core parking, Zen 5 PB2-safe `PROCTHROTTLEMIN=5`); sets `Win32PrioritySeparation=0x18` (Long, Fixed quantum); boosts `llama-server`/`ollama` to `High`; stops/disables safe background services (`SysMain`, `WSearch`, `DiagTrack`, `Spooler`, `WSAIFabricSvc`, `lfsvc`, `MapsBroker`) and updater tasks; cleans desktop startup bloat (quarantining Startup stubs with SHA-256); adds targeted Windows Defender AI path/process exclusions while keeping Real-Time Protection **ON**; opens Private LAN ports (`11434`, `11435`). |
| **`DedicatedAI`** | **1 controlled reboot** | Everything in `Safe`, plus stops/disables GPU-attached & vendor bloat (`SaladBowl`, `NVIDIA Overlay`, `FvSvc`/`PresentMon_x64`, `RadeonSoftware`/`AMDRSSrcExt`/`AMD Crash Defender`/`AMD External Events`, `Adobe*`, `GigabyteUpdateService`), disables `MMAgent` `MemoryCompression` + Prefetch, grants `SeLockMemoryPrivilege` via `secedit`, and disables VBS/HVCI (`DeviceGuard` / `HypervisorEnforcedCodeIntegrity`) while leaving `bcdedit hypervisorlaunchtype` intact by default so WSL2 remains usable. |

## Quick Start

```powershell
# 1. (Optional) Copy server-mode.example.json -> server-mode.local.json to customize
#    machine-specific AI exclusion paths and protected process/service allowlists.
Copy-Item .\server-mode.example.json .\server-mode.local.json

# 2. Preview all changes with zero mutations
.\server-mode.ps1 -Action Apply -Profile DedicatedAI -DryRun

# 3. Apply Server Mode (Run PowerShell as Administrator)
.\server-mode.ps1 -Action Apply -Profile Safe
# Or full Dedicated AI profile (1 reboot):
.\server-mode.ps1 -Action Apply -Profile DedicatedAI

# 4. Install Admin-ACL Tray Helper (enables zero-UAC toggling from LocalAideMonitor's tray icon)
.\server-mode.ps1 -Action InstallHelper

# 5. Inspect Health & Benchmark
.\scripts\server-health.ps1
.\scripts\server-health.ps1 -Json
.\scripts\bench-inference.ps1 -Endpoint http://127.0.0.1:11434 -Model qwen4-35b-a3b:iq4xs

# 6. 1-Command Rollback to Normal Desktop Mode
.\restore-server-mode.ps1                   # Live restore (0 reboot)
.\restore-server-mode.ps1 -RevertBootTier   # Full baseline restore (reverts VBS/MemCompression, 1 reboot)
```

## Safety & Reversibility Guarantees

- **Write-Once Immutable Baseline (`state/baseline-snapshot.json`):** Original power scheme GUID, raw registry service `Start` + `DelayedAutostart`, `RegistryValueKind`, Startup stubs (SHA-256 quarantined, never deleted), Defender delta exclusions, `MMAgent`, `SeLockMemoryPrivilege`, and `DeviceGuard` values are captured once and never overwritten by repeat runs.
- **Strict Allowlist First:** Core OS, networking (`sshd`, `Tailscale`, `WireGuard*`, `SharedAccess`), display driver (`NVDisplay.ContainerLocalSystem`), AI engine (`llama-server`, `llama-router.mjs`), and custom protected processes/command lines can never be stopped or disabled.
- **Defender Stays ON:** Never disables Real-Time Protection; rejects root drives and generic interpreters (`node.exe`, `powershell.exe`, `python.exe`).
- **Admin-ACL Tray Security Boundary:** `InstallHelper` deploys scripts into `C:\ProgramData\LocalAideServerMode\bin` (`Users: ReadAndExecute`) behind 5 argument-free action-pinned Scheduled Tasks (`\LocalAideServerMode\*`) with user-SID execute permissions.

## Automated Tests & Mirror Sync

```powershell
# Run pure PowerShell 5.1 AST + unit + dry-run + rollback tests
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\tests\ServerMode.Tests.ps1

# Verify SHA-256 mirror parity against local-aide-server
.\scripts\sync-mirror.ps1 -TargetDir %USERPROFILE%\local-aide-server -VerifyOnly
```

## License
MIT — see [LICENSE](LICENSE).
