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

# Add LAN inbound firewall rules when elevated (used in Oflo Host PC mode)
$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if ($isAdmin) {
    $rules = @(
        @{ Name = 'Oflo Router LAN TCP 11434'; Proto = 'TCP'; Port = 11434 },
        @{ Name = 'Oflo Control LAN TCP 11435'; Proto = 'TCP'; Port = 11435 },
        @{ Name = 'Oflo Discovery LAN UDP 11437'; Proto = 'UDP'; Port = 11437 }
    )
    foreach ($r in $rules) {
        if (-not (Get-NetFirewallRule -DisplayName $r.Name -ErrorAction SilentlyContinue)) {
            New-NetFirewallRule -DisplayName $r.Name -Direction Inbound -Protocol $r.Proto -LocalPort $r.Port -Action Allow -Profile Private,Domain | Out-Null
            Write-Host "Added Windows Firewall inbound rule: $($r.Name) (Private/Domain)."
        }
    }
} else {
    Write-Host "Note: When running this PC as an Oflo Host PC, run this script once as Administrator (or allow inbound TCP 11434/11435 and UDP 11437 on Private networks) so LAN Client PCs can connect."
}
