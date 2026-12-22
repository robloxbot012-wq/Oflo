## Summary
Describe what this PR changes and why.

Closes #(issue)

## Changes
- ...

## Verification
Check all suites verified locally:
- [ ] `dotnet test local-aide\monitor\Tests\Oflo.Tests.csproj -c Release --nologo`
- [ ] `$env:RUSTFLAGS="-D warnings"; cargo test --manifest-path rust\Cargo.toml`
- [ ] `cargo test --manifest-path local-aide\monitor\rust-engine\Cargo.toml`
- [ ] `python -m unittest discover -s local-aide\training-staging\tests -p "test_*.py"`
- [ ] `powershell -NoProfile -ExecutionPolicy Bypass -File server-mode\tests\ServerMode.Tests.ps1`
- [ ] `node --test test\oflo-switch-engine.test.mjs`

## Checklist
- [ ] No personal usernames, private IPs, secrets, or compiled binaries committed
- [ ] PowerShell scripts remain Windows PowerShell 5.1 compatible
- [ ] Docs updated if behavior or `harnesses.json` changed
