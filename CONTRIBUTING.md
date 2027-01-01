# Contributing to Offload

Thank you for your interest in contributing to **Offload**! Whether you want to add a new AI coding harness, optimize the Rust router/MCP hot path, improve the WPF desktop app, or refine scheduled local training, we welcome your pull requests and issues.

Please note that this project follows our [Code of Conduct](CODE_OF_CONDUCT.md).

---

## Quick Setup

```powershell
git clone https://github.com/robloxbot012-wq/Offload.git
cd Offload

# Verify everything builds and passes before making changes:
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build-oflo.ps1 -StageOnly
```

---

## Adding a New AI Harness

Offload's 14 built-in harnesses are driven declaratively by [`harnesses.json`](harnesses.json) (embedded directly into `Oflo.exe` at build time). Adding a new IDE, CLI, or editor extension rarely requires custom UI code:

1. **Add an entry** to the `"harnesses"` array in [`harnesses.json`](harnesses.json):

```json
{
  "id": "my-tool",
  "displayName": "My AI Tool",
  "shortBadge": "MT",
  "category": "cli",
  "connectMode": "mcp-json",
  "accentColorDark": "#38BDF8",
  "accentColorLight": "#0369A1",
  "detectPaths": [
    "{userProfile}/.my-tool"
  ],
  "executables": ["my-tool.exe", "my-tool.cmd"],
  "capabilities": ["mcp", "openaiBaseUrl"],
  "mcpServerKey": "local-aide",
  "openaiCompatible": true,
  "cloudUsageProvider": "multi",
  "configTargets": [
    {
      "path": "{userProfile}/.my-tool/mcp.json",
      "format": "json",
      "pointer": "/mcpServers",
      "entryKey": "local-aide",
      "entryShape": "standard-stdio"
    }
  ],
  "sessionSources": [],
  "usageSources": []
}
```

2. **Supported path tokens:** `{userProfile}`, `{appData}`, `{localAppData}`, `{detectedPath}` (for VS Code/Cursor/Windsurf extension storage). `{userProfile}` also expands from `HOME` on macOS/Linux. Absolute `/Applications/*.app` detect paths are allowed. On Unix, Windows `*.exe` / `*.cmd` executable names also search the unsuffixed PATH name (`Cursor.exe` → `cursor`), and `mcpBinaryName` `oflo-mcp.exe` resolves to `oflo-mcp`.
3. **Supported `entryShape` values:** `standard-stdio`, `vscode-stdio`, `cline-stdio`, `codex-toml`, `opencode-local`, `continue-yaml`, `aider-yaml`, `zed-context-server`. If your tool requires a new config shape or session/usage parser, wire it cleanly in `local-aide/monitor/Services/` and add unit tests in `local-aide/monitor/Tests/`.
4. **Honest telemetry rule:** Never fabricate token counts or transcripts. If a harness encrypts or omits usage logs, set `"provenance": "unavailable"` (see the `windsurf` entry in `harnesses.json`) so Offload reports honest status while tracking exact local offload savings.
5. **Update docs & tests:** Add unit tests covering config read/write idempotency and rollback, then update the supported harnesses table in [`README.md`](README.md).

---

## Coding Conventions

- **Windows PowerShell 5.1 compatibility (`.ps1` / `.psm1`):** All scripts under `scripts/` and `server-mode/` must run on built-in Windows PowerShell 5.1. Do **not** use PowerShell 7-only operators (`&&`, `||`, `??`, ternary `?:`). Check `$LASTEXITCODE` explicitly for native commands.
- **Rust (`rust/` and `local-aide/monitor/rust-engine/`):** Must compile and pass tests cleanly under `RUSTFLAGS="-D warnings"`. Keep the hot path allocation-light and dependency-minimal.
- **C# / WPF (`local-aide/monitor/`):** Targets `net6.0-windows` with `<Nullable>enable</Nullable>`. Preserve the monochrome pixel-terminal design tokens (both Dark and Light themes) and never commit personal paths, usernames, IPs, or secrets.
- **Python (`local-aide/training-staging/`):** Standard-library `unittest` tests must run offline with zero GPU or network dependency.
- **Privacy & Security Hygiene:**
  - Never hardcode personal usernames, private LAN IPs, Tailscale IPs, API keys, or tokens. Use generic placeholders (`C:\Users\dev`, `127.0.0.1`, `192.168.1.50`) or environment variables (`USERPROFILE`, `LOCALAPPDATA`).
  - Mutating LAN endpoints must preserve strict RFC1918 + loopback authorization checks.

---

## Running All Test Suites

Run every suite before opening a PR:

```powershell
# 1. Native Rust graph engine (build + test)
cargo build --release --manifest-path local-aide\monitor\rust-engine\Cargo.toml
cargo test --manifest-path local-aide\monitor\rust-engine\Cargo.toml

# 2. Rust workspace (zero warnings enforced)
$env:RUSTFLAGS = "-D warnings"
cargo test --manifest-path rust\Cargo.toml

# 3. .NET 6 WPF & service tests
dotnet test local-aide\monitor\Tests\Oflo.Tests.csproj -c Release --nologo

# 4. Python training-staging unit tests
python -m unittest discover -s local-aide\training-staging\tests -p "test_*.py"

# 5. PowerShell 5.1 Server Mode tests
powershell -NoProfile -ExecutionPolicy Bypass -File server-mode\tests\ServerMode.Tests.ps1

# 6. Node.js switch-engine tests
node --test test\oflo-switch-engine.test.mjs
```

---

## Pull Request Checklist

- [ ] Focused, well-scoped diff with clear commit messages
- [ ] All relevant test suites pass locally (and GitHub Actions CI passes)
- [ ] Zero compiled binaries (`.exe`, `.dll`, `.pdb`), runtime state (`state/`, `logs/`), or personal paths/secrets staged
- [ ] Documentation (`README.md`, `harnesses.json`, or script comments) updated if user-facing behavior changed
- [ ] Contributions are submitted under the repository's [MIT License](LICENSE)
