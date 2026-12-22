[CmdletBinding()]
param(
    [switch]$StageOnly,
    [switch]$SkipRustBuild,
    [switch]$SkipStartupRegistration
)

$ErrorActionPreference = 'Stop'
$RepoRoot              = Split-Path -Parent $PSScriptRoot
$MonitorDir            = Join-Path $RepoRoot 'local-aide\monitor'
$MonitorCsproj         = Join-Path $MonitorDir 'Oflo.csproj'
$MonitorDistDir        = Join-Path $MonitorDir 'dist'
$MonitorDistExe        = Join-Path $MonitorDistDir 'Oflo.exe'
$AssetIcon             = Join-Path $MonitorDir 'Assets\app.ico'
$RustEngineDll         = Join-Path $MonitorDir 'rust-engine\target\release\jstack_graph_engine.dll'
$RustBinDir            = Join-Path $RepoRoot 'rust\bin'
$McpExe                = Join-Path $RustBinDir 'oflo-mcp.exe'
$DistDir               = Join-Path $RepoRoot 'dist'
$DistExe               = Join-Path $DistDir 'Oflo.exe'
$StageDir              = Join-Path $RepoRoot 'dist-stage'
$StageExe              = Join-Path $StageDir 'Oflo.exe'
$StateDir              = Join-Path $env:USERPROFILE 'local-aide\state'
$BuildRustScript       = Join-Path $PSScriptRoot 'build-rust.ps1'
$RegisterStartupScript = Join-Path $PSScriptRoot 'register-startup.ps1'

if (-not $SkipRustBuild) {
    Write-Host '[1/4] Building Rust native stack (jstack_graph_engine.dll, oflo-mcp.exe, jstack-fast.exe, jstack-router.exe)...' -ForegroundColor Cyan
    if (-not (Test-Path -LiteralPath $BuildRustScript)) {
        throw "Rust build script not found at $BuildRustScript"
    }
    & powershell -NoProfile -ExecutionPolicy Bypass -File $BuildRustScript -InstallToLocalAide
    if ($LASTEXITCODE -ne 0) {
        throw "scripts/build-rust.ps1 failed (exit $LASTEXITCODE)"
    }
} else {
    Write-Host '[1/4] Skipping Rust build (-SkipRustBuild).' -ForegroundColor DarkGray
    if (-not (Test-Path -LiteralPath $RustEngineDll)) {
        Write-Warning "Native graph engine DLL not found at $RustEngineDll. WPF Oflo.exe will publish without embedded jstack_graph_engine.dll unless scripts/build-rust.ps1 is run."
    }
}

if (-not (Test-Path -LiteralPath $MonitorCsproj)) {
    throw "Oflo WPF project not found at $MonitorCsproj"
}

if (Test-Path -LiteralPath $StageDir) {
    Remove-Item -LiteralPath $StageDir -Recurse -Force
}

Write-Host '[2/4] Publishing single-file WPF Oflo.exe (Release, win-x64, embedded Rust jstack_graph_engine.dll)...' -ForegroundColor Cyan
& dotnet publish $MonitorCsproj -c Release -r win-x64 --self-contained true -p:PublishSingleFile=true -p:IncludeNativeLibrariesForSelfExtract=true -o $StageDir
if ($LASTEXITCODE -ne 0) {
    throw "dotnet publish failed for $MonitorCsproj (exit $LASTEXITCODE)"
}
if (-not (Test-Path -LiteralPath $StageExe)) {
    throw "Expected single-file WPF Oflo.exe not found at $StageExe"
}

Write-Host '[3/4] Running isolated standalone --self-test (Oflo.exe and rust/bin/oflo-mcp.exe)...' -ForegroundColor Cyan
if (-not (Test-Path -LiteralPath $McpExe)) {
    throw "Expected native MCP binary not found at $McpExe. Run scripts/build-rust.ps1 first."
}
$isolatedDir = Join-Path $env:TEMP ('oflo-standalone-selftest-' + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $isolatedDir -Force | Out-Null
try {
    $isolatedExe = Join-Path $isolatedDir 'Oflo.exe'
    Copy-Item -Force -LiteralPath $StageExe -Destination $isolatedExe
    $stProc = Start-Process -FilePath $isolatedExe -ArgumentList '--self-test' -WorkingDirectory $isolatedDir -Wait -PassThru
    if ($stProc.ExitCode -ne 0) {
        $errLog = Join-Path $StateDir 'self-test-error.log'
        if (Test-Path -LiteralPath $errLog) {
            Write-Warning (Get-Content -LiteralPath $errLog -Raw)
        }
        throw "Isolated standalone Oflo.exe --self-test failed (exit $($stProc.ExitCode))"
    }

    $mcpProc = Start-Process -FilePath $McpExe -ArgumentList '--self-test' -WorkingDirectory $isolatedDir -Wait -PassThru -NoNewWindow
    if ($mcpProc.ExitCode -ne 0) {
        throw "rust/bin/oflo-mcp.exe --self-test failed (exit $($mcpProc.ExitCode))"
    }
} finally {
    Remove-Item -LiteralPath $isolatedDir -Recurse -Force -ErrorAction SilentlyContinue
}

if ($StageOnly) {
    $sizeMb = [Math]::Round((Get-Item -LiteralPath $StageExe).Length / 1MB, 2)
    Write-Host "StageOnly complete: verified standalone $StageExe ($sizeMb MB, Oflo.exe --self-test and oflo-mcp.exe --self-test exit 0). Running tray process and dist/ untouched." -ForegroundColor Green
    exit 0
}

Write-Host '[4/4] Stopping running Oflo / LocalAideMonitor, deploying dist/Oflo.exe + local-aide/monitor/dist/Oflo.exe, and launching...' -ForegroundColor Cyan
foreach ($procName in @('Oflo', 'LocalAideMonitor')) {
    Get-Process -Name $procName -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
}
Start-Sleep -Milliseconds 700

New-Item -ItemType Directory -Force -Path $DistDir | Out-Null
New-Item -ItemType Directory -Force -Path $MonitorDistDir | Out-Null

foreach ($pattern in @('LocalAideMonitor.exe', '*.dll', '*.pdb', '*.deps.json', '*.runtimeconfig.json')) {
    Get-ChildItem -Path $MonitorDistDir -Filter $pattern -File -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue
}

foreach ($targetExe in @($DistExe, $MonitorDistExe)) {
    for ($attempt = 1; $attempt -le 8; $attempt++) {
        try {
            Copy-Item -Force -LiteralPath $StageExe -Destination $targetExe
            break
        } catch {
            if ($attempt -eq 8) { throw }
            Start-Sleep -Milliseconds 500
        }
    }
}

if (Test-Path -LiteralPath $AssetIcon) {
    foreach ($targetDir in @($DistDir, $MonitorDistDir)) {
        Copy-Item -Force -LiteralPath $AssetIcon -Destination (Join-Path $targetDir 'app.ico')
    }
}

if (-not $SkipStartupRegistration) {
    if (Test-Path -LiteralPath $RegisterStartupScript) {
        & powershell -NoProfile -ExecutionPolicy Bypass -File $RegisterStartupScript
        if ($LASTEXITCODE -ne 0) {
            throw "scripts/register-startup.ps1 failed (exit $LASTEXITCODE)"
        }
    }
}

Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = "`"$DistExe`"" } | Out-Null
Remove-Item -LiteralPath $StageDir -Recurse -Force -ErrorAction SilentlyContinue
$deployedMb = [Math]::Round((Get-Item -LiteralPath $DistExe).Length / 1MB, 2)
Write-Host "Done! Hybrid WPF Oflo.exe ($deployedMb MB) deployed to dist\Oflo.exe and local-aide\monitor\dist\Oflo.exe and launched." -ForegroundColor Green
