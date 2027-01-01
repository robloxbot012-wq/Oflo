<#
.SYNOPSIS
    Packages complete, self-contained GitHub Release assets for Offload (Oflo) and OfloNode with ALL runtime dependencies.
.DESCRIPTION
    Creates:
      - offload-win-x64.zip   (Oflo.exe, all 7 rust\bin\*.exe + jstack_graph_engine.dll + fatbins\, server-mode\,
                               local-aide\engine\, local-aide\scripts\, full local-aide\training-staging\,
                               training-cluster\, graphify\ runtime package, bin\offload.mjs, harnesses.json, package.json,
                               scripts\, Install-Oflo-Dependencies.bat, DEPENDENCIES.md, LICENSE, README.md, MANIFEST.json)
      - oflo-node-win-x64.zip (OfloNode.exe, oflo-node.exe, oflo-verifyd.exe, app.ico, server-mode\,
                               worker local-aide\training-staging\, scripts\install-dependencies.ps1,
                               Install-Oflo-Dependencies.bat, DEPENDENCIES.md, LICENSE, MANIFEST.json)
      - install-dependencies.ps1 (standalone copy for direct download)
      - SHA256SUMS.txt
.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\package-github-release.ps1 -OutputDir .\release-out
#>
[CmdletBinding()]
param(
    [string]$OutputDir = "",
    [string]$Version = "",
    [string]$OfloExePath = "",
    [string]$OfloNodeExePath = "",
    [string]$OfloNodeDaemonExePath = "",
    [string]$StrataZipPath = ""
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($Version)) {
    $pkg = Get-Content -LiteralPath (Join-Path $RepoRoot "package.json") -Raw | ConvertFrom-Json
    $Version = [string]$pkg.version
}
if ([string]::IsNullOrWhiteSpace($OutputDir)) {
    $OutputDir = Join-Path $RepoRoot ("release-dist\v" + $Version)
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
        [string[]]$ExcludeFilePatterns = @("*.pyc", "*.pyo", "verify-*.mjs")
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
        # Prevent nested duplicate lib\lib or scripts\scripts trees from entering release archives
        if ($rel -match '(^|\\)(lib\\lib|scripts\\scripts)(\\|$)') { continue }
        foreach ($pat in $ExcludeFilePatterns) {
            if ($f.Name -like $pat) { $skip = $true; break }
        }
        if ($skip) { continue }
        [void](Copy-FileSafe -Src $f.FullName -Dst (Join-Path $DstDir $rel))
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
            "Microsoft.VCRedist.2015+.x64",
            "OpenJS.NodeJS.LTS",
            "Git.Git",
            "Ollama.Ollama",
            "ggml-org/llama.cpp (CUDA/Vulkan/CPU)",
            "Python 3.12 + local-aide/training-staging/.venv (PyTorch CUDA/CPU + transformers + peft + trl + bitsandbytes + datasets + safetensors + graphify)"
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

if (Test-Path -LiteralPath $OutputDir) { Remove-Item -LiteralPath $OutputDir -Recurse -Force }
$stageOflo = Join-Path $OutputDir "_stage_oflo"
New-Item -ItemType Directory -Path $stageOflo -Force | Out-Null

# =========================================================================
# 1. Stage offload-win-x64.zip (Full Unified Oflo Desktop + ALL Dependencies)
# =========================================================================
Write-Host "[package] Staging offload-win-x64 (v$Version)..." -ForegroundColor Cyan

# Core binary + icon
[void](Copy-FileSafe $ofloExe (Join-Path $stageOflo "Oflo.exe"))
$appIcon = @((Join-Path $RepoRoot "dist\app.ico"), (Join-Path $RepoRoot "local-aide\monitor\Assets\app.ico")) | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
if ($appIcon) { [void](Copy-FileSafe $appIcon (Join-Path $stageOflo "app.ico")) }

# ALL 7 Rust binaries (including v8 Blackwell engine + RPC + bench) + native graph engine DLL
foreach ($rb in @("oflo-mcp.exe", "jstack-router.exe", "jstack-fast.exe", "oflo-verifyd.exe", "oflo-engine.exe", "oflo-rpc.exe", "oflo-bench.exe")) {
    $srcRb = Join-Path $RepoRoot "rust\bin\$rb"
    if (-not (Test-Path -LiteralPath $srcRb)) {
        throw "Required Rust binary missing: $srcRb"
    }
    [void](Copy-FileSafe $srcRb (Join-Path $stageOflo "rust\bin\$rb"))
}
if ($graphDll) {
    [void](Copy-FileSafe $graphDll (Join-Path $stageOflo "rust\bin\jstack_graph_engine.dll"))
}

# Bundle multi-arch CUDA fatbins (common, sm120, sm100, sm8x) if present
$fatbinsSrcDir = @(
    (Join-Path $RepoRoot "cuda\build\fatbins"),
    (Join-Path $RepoRoot "cuda\fatbins"),
    (Join-Path $RepoRoot "rust\bin\fatbins")
) | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
if ($fatbinsSrcDir) {
    Copy-TreeFiltered -SrcDir $fatbinsSrcDir -DstDir (Join-Path $stageOflo "rust\bin\fatbins") -ExcludeDirs @() -ExcludeFilePatterns @()
}

# Server Mode v2.1 toolkit
Copy-TreeFiltered -SrcDir (Join-Path $RepoRoot "server-mode") -DstDir (Join-Path $stageOflo "server-mode")

# Engine orchestrator + local-aide runtime scripts + policies
Copy-TreeFiltered -SrcDir (Join-Path $RepoRoot "local-aide\engine") -DstDir (Join-Path $stageOflo "local-aide\engine")
Copy-TreeFiltered -SrcDir (Join-Path $RepoRoot "local-aide\scripts") -DstDir (Join-Path $stageOflo "local-aide\scripts")
[void](Copy-FileSafe (Join-Path $RepoRoot "local-aide\path-policy.json") (Join-Path $stageOflo "local-aide\path-policy.json"))
[void](Copy-FileSafe (Join-Path $RepoRoot "local-aide\stats.ps1") (Join-Path $stageOflo "local-aide\stats.ps1"))

# Complete LoRA & DiLoCo cluster training stack (ALL scripts, configs, benchmarks, gold.jsonl, setup-venv.ps1, requirements)
Copy-TreeFiltered -SrcDir (Join-Path $RepoRoot "local-aide\training-staging") -DstDir (Join-Path $stageOflo "local-aide\training-staging")

# Hardware-agnostic containerized multi-PC training cluster stack
if (Test-Path -LiteralPath (Join-Path $RepoRoot "training-cluster")) {
    Copy-TreeFiltered -SrcDir (Join-Path $RepoRoot "training-cluster") -DstDir (Join-Path $stageOflo "training-cluster") -ExcludeDirs @(".git", ".venv", "__pycache__", ".pytest_cache", "node_modules", "dist", "build")
}

# Bundled Graphify AST engine (runtime package + metadata + license)
Copy-TreeFiltered -SrcDir (Join-Path $RepoRoot "graphify\graphify") -DstDir (Join-Path $stageOflo "graphify\graphify")
foreach ($gf in @("pyproject.toml", "LICENSE", "LICENSE-MIT", "NOTICE", "README.md")) {
    [void](Copy-FileSafe (Join-Path $RepoRoot "graphify\$gf") (Join-Path $stageOflo "graphify\$gf"))
}

# CLI, harnesses registry, scripts, 1-click dependency bootstrapper, and docs
[void](Copy-FileSafe (Join-Path $RepoRoot "bin\offload.mjs") (Join-Path $stageOflo "bin\offload.mjs"))
foreach ($rf in @("package.json", "harnesses.json", "LICENSE", "README.md", "DEPENDENCIES.md", "Install-Oflo-Dependencies.bat")) {
    [void](Copy-FileSafe (Join-Path $RepoRoot $rf) (Join-Path $stageOflo $rf))
}
foreach ($sf in @("install-dependencies.ps1", "ensure-oflo-firewall.ps1", "register-startup.ps1", "reset-server-backend.ps1", "build-oflo.ps1", "build-rust.ps1", "package-github-release.ps1")) {
    [void](Copy-FileSafe (Join-Path $RepoRoot "scripts\$sf") (Join-Path $stageOflo "scripts\$sf"))
}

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
$releaseAssets = New-Object 'System.Collections.Generic.List[string]'
$releaseAssets.Add($zipOflo) | Out-Null
$releaseAssets.Add($standaloneDeps) | Out-Null

# Optional CI-built Strata C++/CUDA drop-in companion archive (`strata-win-cuda12.zip`)
$resolvedStrataZip = $StrataZipPath
if ([string]::IsNullOrWhiteSpace($resolvedStrataZip)) {
    $candidates = @(
        (Join-Path $RepoRoot "dist\strata-win-cuda12.zip"),
        (Join-Path $RepoRoot "local-aide\engine\strata-win-cuda12.zip"),
        (Join-Path $env:USERPROFILE "local-aide\engine\strata-win-cuda12.zip")
    )
    $resolvedStrataZip = $candidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
}
$strataOutZip = Join-Path $OutputDir "strata-win-cuda12.zip"
if (-not [string]::IsNullOrWhiteSpace($resolvedStrataZip) -and (Test-Path -LiteralPath $resolvedStrataZip)) {
    [void](Copy-FileSafe $resolvedStrataZip $strataOutZip)
    $releaseAssets.Add($strataOutZip) | Out-Null
} elseif (Test-Path -LiteralPath (Join-Path $RepoRoot "local-aide\engine\strata\llama-server.exe")) {
    Write-Host "[package] Compressing strata-win-cuda12.zip from local-aide\engine\strata..." -ForegroundColor Cyan
    Compress-Archive -Path (Join-Path $RepoRoot "local-aide\engine\strata\*") -DestinationPath $strataOutZip -Force
    $releaseAssets.Add($strataOutZip) | Out-Null
}

foreach ($asset in $releaseAssets) {
    $hash = (Get-FileHash -LiteralPath $asset -Algorithm SHA256).Hash.ToLowerInvariant()
    $sumLines.Add("$hash  $(Split-Path -Leaf $asset)") | Out-Null
}
$shaFile = Join-Path $OutputDir "SHA256SUMS.txt"
$sumLines | Set-Content -LiteralPath $shaFile -Encoding ASCII

# Clean staging dir
Remove-Item -LiteralPath $stageOflo -Recurse -Force -ErrorAction SilentlyContinue

$ofloMb = [math]::Round((Get-Item -LiteralPath $zipOflo).Length / 1MB, 2)
$strataNote = if (Test-Path -LiteralPath $strataOutZip) {
    ", strata-win-cuda12.zip=$([math]::Round((Get-Item -LiteralPath $strataOutZip).Length / 1MB, 2))MB"
} else { "" }
Write-Host "[package] DONE (v$Version): offload-win-x64.zip=${ofloMb}MB$strataNote, install-dependencies.ps1, SHA256SUMS.txt -> $OutputDir" -ForegroundColor Green
