#Requires -Version 5.1
<#
.SYNOPSIS
    Packages a lean, self-contained GitHub Release asset for Offload (Oflo) on Windows x64.
.DESCRIPTION
    Creates:
      - offload-win-x64.zip     (Oflo.exe, app.ico, all 7 rust\bin\*.exe + jstack_graph_engine.dll,
                                 rust\bin\fatbins\, server-mode\, scripts\, harnesses.json,
                                 Install-Oflo-Dependencies.bat, DEPENDENCIES.md, LICENSE, README.md, MANIFEST.json)
      - install-dependencies.ps1 (standalone copy for direct download)
      - SHA256SUMS.txt

    Enforces a strict repeated-segment path guard that rejects any foo\foo\ nested directory path.
.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\package-github-release.ps1 -OutputDir .\release-out
#>
[CmdletBinding()]
param(
    [string]$OutputDir = "",
    [string]$Version = "",
    [string]$OfloExePath = ""
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($Version)) {
    $pkgPath = Join-Path $RepoRoot "package.json"
    if (Test-Path -LiteralPath $pkgPath) {
        $pkg = Get-Content -LiteralPath $pkgPath -Raw | ConvertFrom-Json
        $Version = [string]$pkg.version
    }
    if ([string]::IsNullOrWhiteSpace($Version)) {
        $Version = "0.1.0"
    }
}
if ([string]::IsNullOrWhiteSpace($OutputDir)) {
    $OutputDir = Join-Path $RepoRoot ("release-dist\v" + $Version)
}

function Assert-NoRepeatedPathSegment {
    param(
        [Parameter(Mandatory = $true)][string]$RelativePath,
        [string]$Context = "package"
    )
    $norm = $RelativePath.Replace('/', '\').Trim('\')
    if ([string]::IsNullOrWhiteSpace($norm)) { return }
    $segments = $norm.Split('\')
    for ($i = 1; $i -lt $segments.Length; $i++) {
        if ($segments[$i] -ieq $segments[$i - 1]) {
            throw "[$Context] Repeated-segment path guard rejected nested duplicate path: '$RelativePath' (duplicate segment '$($segments[$i])')"
        }
    }
}

function Copy-FileSafe {
    param([string]$Src, [string]$Dst)
    if (-not (Test-Path -LiteralPath $Src)) { return $false }
    $parent = Split-Path -Parent $Dst
    if (-not (Test-Path -LiteralPath $parent)) {
        New-Item -ItemType Directory -Path $parent -Force | Out-Null
    }
    Copy-Item -LiteralPath $Src -Destination $Dst -Force
    return $true
}

function Copy-TreeFiltered {
    param(
        [string]$SrcDir,
        [string]$DstDir,
        [string[]]$ExcludeDirs = @(".git", ".venv", "__pycache__", ".pytest_cache", "unsloth_compiled_cache", "checkpoints", "adapters", "datasets", "node_modules", "tests", "logs", "state", "reports"),
        [string[]]$ExcludeFilePatterns = @("*.pyc", "*.pyo", "verify-*.mjs", "*.old", "*.tmp", "*.bak")
    )
    if (-not (Test-Path -LiteralPath $SrcDir)) { return }
    New-Item -ItemType Directory -Path $DstDir -Force | Out-Null
    $srcFull = (Resolve-Path -LiteralPath $SrcDir).Path.TrimEnd('\')
    $files = Get-ChildItem -LiteralPath $srcFull -Recurse -File -ErrorAction SilentlyContinue
    foreach ($f in $files) {
        $rel = $f.FullName.Substring($srcFull.Length).TrimStart('\')
        $segments = $rel.Split('\')
        $skip = $false
        if ($segments.Length -gt 1) {
            foreach ($seg in $segments[0..($segments.Length - 2)]) {
                if ($ExcludeDirs -contains $seg) { $skip = $true; break }
            }
        }
        if ($skip) { continue }
        # Hard guard: reject any foo\foo\ recursive self-nested directory structure
        Assert-NoRepeatedPathSegment -RelativePath $rel -Context "Copy-TreeFiltered($SrcDir)"
        foreach ($pat in $ExcludeFilePatterns) {
            if ($f.Name -like $pat) { $skip = $true; break }
        }
        if ($skip) { continue }
        [void](Copy-FileSafe -Src $f.FullName -Dst (Join-Path $DstDir $rel))
    }
}

function Assert-StageTreeClean {
    param([Parameter(Mandatory = $true)][string]$StageDir)
    $stageFull = (Resolve-Path -LiteralPath $StageDir).Path.TrimEnd('\')
    foreach ($item in (Get-ChildItem -LiteralPath $stageFull -Recurse -Force -ErrorAction SilentlyContinue)) {
        $rel = $item.FullName.Substring($stageFull.Length).TrimStart('\')
        Assert-NoRepeatedPathSegment -RelativePath $rel -Context "StageValidation"
    }
}

function Write-Manifest {
    param([string]$StageDir, [string]$ProductName, [string]$Ver)
    $stageFull = (Resolve-Path -LiteralPath $StageDir).Path.TrimEnd('\')
    $entries = New-Object 'System.Collections.Generic.List[object]'
    [long]$totalBytes = 0
    foreach ($f in (Get-ChildItem -LiteralPath $stageFull -Recurse -File | Sort-Object FullName)) {
        if ($f.Name -eq "MANIFEST.json") { continue }
        $rel = $f.FullName.Substring($stageFull.Length).TrimStart('\').Replace('\', '/')
        $totalBytes += $f.Length
        $entries.Add([ordered]@{
            path = $rel
            bytes = $f.Length
        }) | Out-Null
    }
    $manifest = [ordered]@{
        product = $ProductName
        version = $Ver
        builtUtc = [DateTime]::UtcNow.ToString("o")
        fileCount = $entries.Count
        totalBytes = $totalBytes
        externalBootstrapper = "Install-Oflo-Dependencies.bat"
        externalBootstrapperScript = "scripts/install-dependencies.ps1"
        externalRuntimes = @(
            "Microsoft.VCRedist.2015+.x64"
        )
        optionalTrainingRuntimes = @(
            "Python 3.12 + local-aide/training-staging/.venv (opt-in via -WithTraining)"
        )
        files = $entries
    }
    $manifest | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $StageDir "MANIFEST.json") -Encoding UTF8
}

# Verify built executables exist
$ofloExe = if (-not [string]::IsNullOrWhiteSpace($OfloExePath)) { $OfloExePath } else { Join-Path $RepoRoot "dist\Oflo.exe" }
if (-not (Test-Path -LiteralPath $ofloExe)) {
    throw "Oflo.exe not found at $ofloExe. Run scripts\build-oflo.ps1 first."
}

$graphDll = @(
    (Join-Path $RepoRoot "rust\bin\jstack_graph_engine.dll"),
    (Join-Path $RepoRoot "local-aide\monitor\rust-engine\target\release\jstack_graph_engine.dll"),
    (Join-Path $RepoRoot "local-aide\monitor\bin\Release\net6.0-windows\win-x64\jstack_graph_engine.dll")
) | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
if (-not $graphDll) {
    throw "jstack_graph_engine.dll not found. Run scripts\build-rust.ps1 first."
}

if (Test-Path -LiteralPath $OutputDir) { Remove-Item -LiteralPath $OutputDir -Recurse -Force }
$stageOflo = Join-Path $OutputDir "_stage_oflo"
New-Item -ItemType Directory -Path $stageOflo -Force | Out-Null

# =========================================================================
# 1. Stage offload-win-x64.zip (Oflo.exe + Rust binaries + fatbins/ + server-mode/ + scripts/ + harnesses.json)
# =========================================================================
Write-Host "[package] Staging offload-win-x64 (v$Version)..." -ForegroundColor Cyan

# Core WPF binary + icon
[void](Copy-FileSafe $ofloExe (Join-Path $stageOflo "Oflo.exe"))
$appIcon = @((Join-Path $RepoRoot "dist\app.ico"), (Join-Path $RepoRoot "local-aide\monitor\Assets\app.ico")) | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
if ($appIcon) { [void](Copy-FileSafe $appIcon (Join-Path $stageOflo "app.ico")) }

# ALL 7 native Rust binaries + graph engine DLL
$requiredRustBins = @(
    "oflo-mcp.exe",
    "jstack-router.exe",
    "jstack-fast.exe",
    "oflo-verifyd.exe",
    "oflo-engine.exe",
    "oflo-rpc.exe",
    "oflo-bench.exe"
)
foreach ($rb in $requiredRustBins) {
    $srcRb = Join-Path $RepoRoot "rust\bin\$rb"
    if (-not (Test-Path -LiteralPath $srcRb)) {
        throw "Required Rust binary missing: $srcRb"
    }
    [void](Copy-FileSafe $srcRb (Join-Path $stageOflo "rust\bin\$rb"))
}
[void](Copy-FileSafe $graphDll (Join-Path $stageOflo "rust\bin\jstack_graph_engine.dll"))

# Multi-arch CUDA fatbins (common, sm120, sm100, sm8x) if present
$fatbinsSrcDir = @(
    (Join-Path $RepoRoot "cuda\build\fatbins"),
    (Join-Path $RepoRoot "cuda\fatbins"),
    (Join-Path $RepoRoot "rust\bin\fatbins")
) | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
if ($fatbinsSrcDir) {
    Copy-TreeFiltered -SrcDir $fatbinsSrcDir -DstDir (Join-Path $stageOflo "rust\bin\fatbins") -ExcludeDirs @() -ExcludeFilePatterns @()
}

# Server Mode toolkit (state/ and logs/ excluded by Copy-TreeFiltered)
Copy-TreeFiltered -SrcDir (Join-Path $RepoRoot "server-mode") -DstDir (Join-Path $stageOflo "server-mode")

# Harnesses registry, bootstrapper, and docs
foreach ($rf in @("harnesses.json", "LICENSE", "README.md", "DEPENDENCIES.md", "Install-Oflo-Dependencies.bat")) {
    [void](Copy-FileSafe (Join-Path $RepoRoot $rf) (Join-Path $stageOflo $rf))
}

# PowerShell helper scripts
$releaseScripts = @(
    "install-dependencies.ps1",
    "ensure-oflo-firewall.ps1",
    "register-startup.ps1",
    "reset-server-backend.ps1",
    "build-oflo.ps1",
    "build-rust.ps1",
    "package-github-release.ps1"
)
foreach ($sf in $releaseScripts) {
    [void](Copy-FileSafe (Join-Path $RepoRoot "scripts\$sf") (Join-Path $stageOflo "scripts\$sf"))
}

# Final repeated-segment path guard across entire staging tree
Assert-StageTreeClean -StageDir $stageOflo

Write-Manifest -StageDir $stageOflo -ProductName "Oflo" -Ver $Version

# =========================================================================
# 2. Compress archive + copy standalone bootstrapper + write SHA256SUMS.txt
# =========================================================================
$zipOflo = Join-Path $OutputDir "offload-win-x64.zip"
$standaloneDeps = Join-Path $OutputDir "install-dependencies.ps1"

Write-Host "[package] Compressing offload-win-x64.zip..." -ForegroundColor Cyan
Compress-Archive -Path (Join-Path $stageOflo "*") -DestinationPath $zipOflo -Force
[void](Copy-FileSafe (Join-Path $RepoRoot "scripts\install-dependencies.ps1") $standaloneDeps)

$sumLines = New-Object 'System.Collections.Generic.List[string]'
foreach ($asset in @($zipOflo, $standaloneDeps)) {
    $hash = (Get-FileHash -LiteralPath $asset -Algorithm SHA256).Hash.ToLowerInvariant()
    $sumLines.Add("$hash  $(Split-Path -Leaf $asset)") | Out-Null
}
$shaFile = Join-Path $OutputDir "SHA256SUMS.txt"
$sumLines | Set-Content -LiteralPath $shaFile -Encoding ASCII

# Clean staging dir
Remove-Item -LiteralPath $stageOflo -Recurse -Force -ErrorAction SilentlyContinue

$ofloMb = [math]::Round((Get-Item -LiteralPath $zipOflo).Length / 1MB, 2)
Write-Host "[package] DONE (v$Version): offload-win-x64.zip=${ofloMb}MB, install-dependencies.ps1, SHA256SUMS.txt -> $OutputDir" -ForegroundColor Green
