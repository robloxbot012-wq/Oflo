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

# Ensure LAN inbound firewall rules across ALL profiles (Private, Public, Domain) scoped to RFC1918 + link-local
$fwScript = Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) 'scripts\ensure-oflo-firewall.ps1'
if (Test-Path -LiteralPath $fwScript) {
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $fwScript -ElevateIfNeeded -InstallRoot $distDir
}
