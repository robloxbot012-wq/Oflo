# Register Oflo to auto-start minimized on Windows login (no admin required)
$ErrorActionPreference = 'Stop'
$distDir = Join-Path $PSScriptRoot 'dist'
$exePath = Join-Path $distDir 'Oflo.exe'
if (-not (Test-Path -LiteralPath $exePath)) {
    $exePath = Join-Path $PSScriptRoot 'bin\Release\net6.0-windows\Oflo.exe'
}
if (-not (Test-Path -LiteralPath $exePath)) {
    throw "Oflo.exe not found in $distDir or bin\Release"
}

$runKey = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Run'
if (Get-ItemProperty -Path $runKey -Name 'LocalAideMonitor' -ErrorAction SilentlyContinue) {
    Remove-ItemProperty -Path $runKey -Name 'LocalAideMonitor' -ErrorAction SilentlyContinue
}
Set-ItemProperty -Path $runKey -Name 'Oflo' -Value "`"$exePath`" --minimized"
Write-Host "Registered Windows Startup: Oflo -> `"$exePath`" --minimized"

# Write application-level LAN bind/allowlist policy (RFC1918 + link-local)
$lanScript = Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) 'scripts\ensure-oflo-lan-access.ps1'
if (Test-Path -LiteralPath $lanScript) {
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $lanScript -InstallRoot $distDir
}
