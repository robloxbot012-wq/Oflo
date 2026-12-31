#Requires -Version 5.1
<#
.SYNOPSIS
    Oflo v8 (oflo-engine) benchmark-gated verification harness for Phase 0-4 and 50-subagent optimization waves.
    Enforces:
      1. Disjoint file ownership (optional -AllowedPrefixes)
      2. Zero-llama.cpp & zero-cudart/cublas/mtmd PE import + clean-PATH purity gate (all 6 binaries: oflo-engine, oflo-rpc, oflo-bench, oflo-verifyd, jstack-router, oflo-node)
      3. 0 ULP OfloTile128 repack identity gate (cargo test -p oflo-bw)
      4. Deterministic lossless parity gate (oflo-bench --mode parity: 0 greedy div, L_inf <= 1e-2, cos >= 0.9999)
      5. Hybrid split determinism (100%/60%/20% <= 1e-4) + CoW DeltaNet SSM rollback + 2-stage RPC parity
      6. DXGI WDDM zero-spill (NonLocalUsageDelta == 0 MiB) + real RTX 5080 throughput & TTFT gate
      7. Full workspace regression gate (cargo test/clippy -D warnings, .NET WPF, Node CLI, PS ServerMode)
    Optionally appends a KEEP/REVERT row to benchmarks/decisions.tsv.
#>
[CmdletBinding()]
param(
    [ValidateSet('all', 'ownership', 'purity', 'repack', 'parity', 'hybrid', 'bench', 'regression')]
    [string]$Mode = 'all',
    [string]$RepoRoot = '',
    [string]$Profile = 'release',
    [string]$BaselineJson = '',
    [string]$DecisionsTsv = '',
    [string]$ModelPath = '',
    [string]$ShardPaths = '',
    [string]$Wave = 'P0',
    [string]$SliceId = 'GATE',
    [string]$AgentTier = 'Verifier',
    [string]$AllowedPrefixes = '',
    [string]$BeforeDirtyFileList = '',
    [double]$BeforeDecodeTps = 0.0,
    [double]$BeforePrefillTps = 0.0,
    [double]$BeforeTtftMs = 0.0,
    [switch]$RequireImprovement,
    [switch]$AppendDecision
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

if ([string]::IsNullOrWhiteSpace($RepoRoot)) {
    $RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
} else {
    $RepoRoot = (Resolve-Path $RepoRoot).Path
}

if ([string]::IsNullOrWhiteSpace($BaselineJson)) {
    $BaselineJson = Join-Path $RepoRoot 'benchmarks\baseline_b13642.json'
}
if ([string]::IsNullOrWhiteSpace($DecisionsTsv)) {
    $DecisionsTsv = Join-Path $RepoRoot 'benchmarks\decisions.tsv'
}

$binDir = Join-Path $RepoRoot ("rust\target\$Profile")
$ofloEngineExe = Join-Path $binDir 'oflo-engine.exe'
$ofloRpcExe = Join-Path $binDir 'oflo-rpc.exe'
$ofloBenchExe = Join-Path $binDir 'oflo-bench.exe'
$ofloVerifydExe = Join-Path $binDir 'oflo-verifyd.exe'
$jstackRouterExe = Join-Path $binDir 'jstack-router.exe'
$ofloNodeExe = Join-Path $binDir 'oflo-node.exe'

$gateFailures = New-Object 'System.Collections.Generic.List[string]'
$metrics = [ordered]@{
    ownership_pass   = $null
    purity_pass      = $null
    repack_pass      = $null
    parity_pass      = $null
    parity_l_inf     = $null
    parity_cosine    = $null
    greedy_pass      = $null
    hybrid_pass      = $null
    wddm_spill_mib   = $null
    after_decode_tps = $null
    after_prefill_tps = $null
    after_ttft_ms    = $null
    regression_pass  = $null
}

function Get-JsonProp {
    param($Obj, [string]$Name, $Default = $null)
    if ($null -eq $Obj) { return $Default }
    $p = $Obj.PSObject.Properties[$Name]
    if ($null -eq $p) { return $Default }
    return $p.Value
}

function Find-DumpbinExe {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $vp = (& $vswhere -latest -products * -property installationPath 2>$null | Select-Object -First 1)
        if (-not [string]::IsNullOrWhiteSpace($vp)) {
            $found = Get-ChildItem -Path (Join-Path $vp 'VC\Tools\MSVC') -Filter 'dumpbin.exe' -Recurse -ErrorAction SilentlyContinue |
                Where-Object { $_.FullName -like '*\Hostx64\x64\dumpbin.exe' } |
                Select-Object -First 1 -ExpandProperty FullName
            if ($found) { return $found }
        }
    }
    $cmd = Get-Command dumpbin.exe -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    return $null
}

function Test-OwnershipGate {
    param([string]$PrefixesCsv, [string]$BeforeFile)
    $allowedList = @($PrefixesCsv -split ',' | ForEach-Object { $_.Trim() } | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
    if ($allowedList.Count -eq 0) {
        Write-Host '[OWNERSHIP] SKIP (no -AllowedPrefixes provided)'
        return $true
    }
    $beforeSet = New-Object 'System.Collections.Generic.HashSet[string]' ([System.StringComparer]::OrdinalIgnoreCase)
    if (-not [string]::IsNullOrWhiteSpace($BeforeFile) -and (Test-Path $BeforeFile)) {
        foreach ($line in (Get-Content -Path $BeforeFile)) {
            $norm = ($line.Trim() -replace '\\', '/')
            if ($norm.Length -gt 0) { [void]$beforeSet.Add($norm) }
        }
    }
    Push-Location $RepoRoot
    try {
        $statusLines = @(git status --porcelain)
    } finally {
        Pop-Location
    }
    $violations = New-Object 'System.Collections.Generic.List[string]'
    foreach ($line in $statusLines) {
        if ([string]::IsNullOrWhiteSpace($line) -or $line.Length -lt 4) { continue }
        $rel = ($line.Substring(3).Trim().Trim('"') -replace '\\', '/')
        if ($beforeSet.Contains($rel)) { continue }
        $ok = $false
        foreach ($pref in $allowedList) {
            $prefNorm = ($pref -replace '\\', '/')
            if ($rel.Equals($prefNorm, [System.StringComparison]::OrdinalIgnoreCase) -or
                $rel.StartsWith($prefNorm, [System.StringComparison]::OrdinalIgnoreCase)) {
                $ok = $true
                break
            }
        }
        if (-not $ok) { $violations.Add($rel) }
    }
    if ($violations.Count -gt 0) {
        $msg = "Disjoint ownership violation: $($violations -join ', ')"
        Write-Host "[OWNERSHIP] FAIL: $msg"
        $gateFailures.Add($msg)
        return $false
    }
    Write-Host '[OWNERSHIP] PASS'
    return $true
}

function Test-SingleBinaryPurity {
    param(
        [string]$ExePath,
        [string]$DumpbinExe,
        [ValidateSet('help', 'daemon')]
        [string]$SmokeMode = 'help'
    )
    if (-not (Test-Path $ExePath)) {
        $msg = "Purity binary missing: $ExePath"
        Write-Host "[PURITY] FAIL: $msg"
        $gateFailures.Add($msg)
        return $false
    }
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $out = & $DumpbinExe /dependents $ExePath 2>&1
    } finally {
        $ErrorActionPreference = $prevEap
    }
    $deps = @()
    $inSection = $false
    foreach ($line in $out) {
        $t = "$line".Trim()
        if ($t -eq 'Image has the following dependencies:' -or $t -like 'Image has the following delay load*') {
            $inSection = $true
            continue
        }
        if ($inSection) {
            if ($t -eq 'Summary') { $inSection = $false; continue }
            if ($t -match '\.dll$') { $deps += $t }
        }
    }
    $leaf = Split-Path -Leaf $ExePath
    Write-Host "[PURITY] $leaf imports ($($deps.Count)): $($deps -join ', ')"
    if ($deps.Count -eq 0) {
        $msg = "Failed to parse PE DLL dependencies for $leaf"
        Write-Host "[PURITY] FAIL: $msg"
        $gateFailures.Add($msg)
        return $false
    }
    $forbidden = @($deps | Where-Object { $_ -match '(?i)(llama|ggml|cudart|cublas|mtmd).*\.dll$' })
    if ($forbidden.Count -gt 0) {
        $msg = "Forbidden DLL imports in ${leaf}: $($forbidden -join ', ')"
        Write-Host "[PURITY] FAIL: $msg"
        $gateFailures.Add($msg)
        return $false
    }
    $origPath = $env:PATH
    $tmpOut = Join-Path $env:TEMP ("oflo_purity_out_" + [guid]::NewGuid().ToString('N') + '.txt')
    $tmpErr = Join-Path $env:TEMP ("oflo_purity_err_" + [guid]::NewGuid().ToString('N') + '.txt')
    if ($SmokeMode -eq 'help') {
        try {
            $env:PATH = "$env:SystemRoot\System32;$env:SystemRoot"
            $proc = Start-Process -FilePath $ExePath -ArgumentList '--help' -NoNewWindow -Wait -PassThru -RedirectStandardOutput $tmpOut -RedirectStandardError $tmpErr
            if ($proc.ExitCode -ne 0) {
                $errText = if (Test-Path $tmpErr) { (Get-Content $tmpErr -Raw -ErrorAction SilentlyContinue) } else { '' }
                $msg = "Clean-PATH execution failed for $leaf rc=$($proc.ExitCode) err=$errText"
                Write-Host "[PURITY] FAIL: $msg"
                $gateFailures.Add($msg)
                return $false
            }
        } finally {
            $env:PATH = $origPath
            Remove-Item $tmpOut, $tmpErr -Force -ErrorAction SilentlyContinue
        }
    } else {
        $prevRouterHost = $env:LOCAL_AIDE_ROUTER_HOST
        $prevRouterPort = $env:LOCAL_AIDE_ROUTER_PORT
        $prevInProc = $env:OFLO_ROUTER_IN_PROCESS_V8
        $prevModelPath = $env:OFLO_ROUTER_MODEL_PATH
        $proc = $null
        try {
            $env:PATH = "$env:SystemRoot\System32;$env:SystemRoot"
            $env:LOCAL_AIDE_ROUTER_HOST = '127.0.0.1'
            $env:LOCAL_AIDE_ROUTER_PORT = '0'
            $env:OFLO_ROUTER_IN_PROCESS_V8 = '0'
            $env:OFLO_ROUTER_MODEL_PATH = '__oflo_purity_probe_nonexistent__.gguf'
            $proc = Start-Process -FilePath $ExePath -NoNewWindow -PassThru -RedirectStandardOutput $tmpOut -RedirectStandardError $tmpErr
            $ready = $false
            $deadline = [DateTime]::UtcNow.AddSeconds(5)
            while ([DateTime]::UtcNow -lt $deadline) {
                if ($proc.HasExited) { break }
                if (Test-Path $tmpOut) {
                    $outText = Get-Content $tmpOut -Raw -ErrorAction SilentlyContinue
                    if ($outText -and $outText -match 'listening on http://(127\.0\.0\.1|0\.0\.0\.0):') {
                        $ready = $true
                        break
                    }
                }
                Start-Sleep -Milliseconds 100
            }
            if (-not $ready) {
                $rcStr = if ($proc.HasExited) { "$($proc.ExitCode)" } else { 'timeout' }
                $errText = if (Test-Path $tmpErr) { (Get-Content $tmpErr -Raw -ErrorAction SilentlyContinue) } else { '' }
                $msg = "Clean-PATH daemon startup failed for $leaf rc=$rcStr err=$errText"
                Write-Host "[PURITY] FAIL: $msg"
                $gateFailures.Add($msg)
                return $false
            }
        } finally {
            if ($null -ne $proc -and -not $proc.HasExited) {
                try { $proc.Kill() } catch {}
                try { [void]$proc.WaitForExit(3000) } catch {}
            }
            $env:PATH = $origPath
            if ($null -eq $prevRouterHost) { Remove-Item Env:LOCAL_AIDE_ROUTER_HOST -ErrorAction SilentlyContinue } else { $env:LOCAL_AIDE_ROUTER_HOST = $prevRouterHost }
            if ($null -eq $prevRouterPort) { Remove-Item Env:LOCAL_AIDE_ROUTER_PORT -ErrorAction SilentlyContinue } else { $env:LOCAL_AIDE_ROUTER_PORT = $prevRouterPort }
            if ($null -eq $prevInProc) { Remove-Item Env:OFLO_ROUTER_IN_PROCESS_V8 -ErrorAction SilentlyContinue } else { $env:OFLO_ROUTER_IN_PROCESS_V8 = $prevInProc }
            if ($null -eq $prevModelPath) { Remove-Item Env:OFLO_ROUTER_MODEL_PATH -ErrorAction SilentlyContinue } else { $env:OFLO_ROUTER_MODEL_PATH = $prevModelPath }
            Remove-Item $tmpOut, $tmpErr -Force -ErrorAction SilentlyContinue
        }
    }
    Write-Host "[PURITY] PASS: $leaf"
    return $true
}

function Test-PurityGate {
    $dumpbin = Find-DumpbinExe
    if ([string]::IsNullOrWhiteSpace($dumpbin)) {
        $msg = 'dumpbin.exe not found in Visual Studio Build Tools'
        Write-Host "[PURITY] FAIL: $msg"
        $gateFailures.Add($msg)
        return $false
    }
    $okEngine  = Test-SingleBinaryPurity -ExePath $ofloEngineExe  -DumpbinExe $dumpbin -SmokeMode 'help'
    $okRpc     = Test-SingleBinaryPurity -ExePath $ofloRpcExe     -DumpbinExe $dumpbin -SmokeMode 'help'
    $okBench   = Test-SingleBinaryPurity -ExePath $ofloBenchExe   -DumpbinExe $dumpbin -SmokeMode 'help'
    $okVerifyd = Test-SingleBinaryPurity -ExePath $ofloVerifydExe -DumpbinExe $dumpbin -SmokeMode 'help'
    $okRouter  = Test-SingleBinaryPurity -ExePath $jstackRouterExe -DumpbinExe $dumpbin -SmokeMode 'daemon'
    $okNode    = Test-SingleBinaryPurity -ExePath $ofloNodeExe    -DumpbinExe $dumpbin -SmokeMode 'help'
    return ($okEngine -and $okRpc -and $okBench -and $okVerifyd -and $okRouter -and $okNode)
}

function Test-RepackGate {
    Push-Location $RepoRoot
    $prevFlags = $env:RUSTFLAGS
    try {
        $env:RUSTFLAGS = '-D warnings'
        & cargo test --manifest-path rust\Cargo.toml -p oflo-bw -- --test-threads=1 | Out-Host
        if ($LASTEXITCODE -ne 0) {
            $msg = "oflo-bw 0-ULP repack test failed rc=$LASTEXITCODE"
            Write-Host "[REPACK] FAIL: $msg"
            $gateFailures.Add($msg)
            return $false
        }
        Write-Host '[REPACK] PASS'
        return $true
    } finally {
        if ($null -eq $prevFlags) { Remove-Item Env:RUSTFLAGS -ErrorAction SilentlyContinue } else { $env:RUSTFLAGS = $prevFlags }
        Pop-Location
    }
}

function Invoke-OfloBenchJson {
    param([string[]]$BenchArgs, [string]$Tag)
    if (-not (Test-Path $ofloBenchExe)) {
        $msg = "[$Tag] Missing binary: $ofloBenchExe"
        Write-Host $msg
        $gateFailures.Add($msg)
        return $null
    }
    $outFile = Join-Path $env:TEMP ("oflo_bench_${Tag}_" + [guid]::NewGuid().ToString('N') + '.json')
    try {
        $fullArgs = @($BenchArgs) + @('--json-out', $outFile)
        & $ofloBenchExe @fullArgs | Out-Host
        $rc = $LASTEXITCODE
        if ($rc -ne 0) {
            $msg = "[$Tag] oflo-bench exited rc=$rc"
            Write-Host $msg
            $gateFailures.Add($msg)
            return $null
        }
        if (-not (Test-Path $outFile)) {
            $msg = "[$Tag] oflo-bench did not write JSON report $outFile"
            Write-Host $msg
            $gateFailures.Add($msg)
            return $null
        }
        return (Get-Content -Path $outFile -Raw | ConvertFrom-Json)
    } finally {
        Remove-Item $outFile -Force -ErrorAction SilentlyContinue
    }
}

function Get-DefaultModelArgs {
    $argsList = New-Object 'System.Collections.Generic.List[string]'
    if (-not [string]::IsNullOrWhiteSpace($ModelPath)) {
        $argsList.Add('--model'); $argsList.Add($ModelPath)
    } elseif (Test-Path $BaselineJson) {
        try {
            $b = Get-Content -Path $BaselineJson -Raw | ConvertFrom-Json
            $mObj = Get-JsonProp $b 'model' $null
            $prim = Get-JsonProp $mObj 'primary_shard' $null
            $extras = Get-JsonProp $mObj 'extra_shards' $null
            if (-not [string]::IsNullOrWhiteSpace([string]$prim)) {
                $argsList.Add('--model'); $argsList.Add([string]$prim)
            }
            if ($null -ne $extras -and @($extras).Count -gt 0) {
                $argsList.Add('--shard'); $argsList.Add((@($extras) -join ','))
            }
        } catch {}
    }
    if (-not [string]::IsNullOrWhiteSpace($ShardPaths)) {
        $argsList.Add('--shard'); $argsList.Add($ShardPaths)
    }
    return @($argsList)
}

function Test-ParityGate {
    $argsList = @('--mode', 'parity', '--baseline', $BaselineJson) + (Get-DefaultModelArgs)
    $res = Invoke-OfloBenchJson -BenchArgs $argsList -Tag 'PARITY'
    if ($null -eq $res) { return $false }
    $greedyDiv = [int](Get-JsonProp $res 'greedy_divergences' -1)
    $lInf = [double](Get-JsonProp $res 'max_logit_l_inf' 999.0)
    $cos = [double](Get-JsonProp $res 'min_logit_cosine' 0.0)
    $metrics.parity_l_inf = $lInf
    $metrics.parity_cosine = $cos
    $metrics.greedy_pass = ($greedyDiv -eq 0)
    $ok = ($greedyDiv -eq 0) -and ($lInf -le 1e-2) -and ($cos -ge 0.9999)
    if (-not $ok) {
        $msg = "Parity gate failed: greedy_div=$greedyDiv l_inf=$lInf cosine=$cos"
        Write-Host "[PARITY] FAIL: $msg"
        $gateFailures.Add($msg)
        return $false
    }
    Write-Host "[PARITY] PASS: greedy_div=0 l_inf=$lInf cosine=$cos"
    return $true
}

function Test-HybridGate {
    $modelArgs = Get-DefaultModelArgs
    $res = Invoke-OfloBenchJson -BenchArgs (@('--mode', 'hybrid-det') + $modelArgs) -Tag 'HYBRID'
    if ($null -eq $res) { return $false }
    $delta = [double](Get-JsonProp $res 'max_split_logit_delta' 999.0)
    if ($delta -gt 1e-4) {
        $msg = "Hybrid determinism delta exceeded 1e-4: $delta"
        Write-Host "[HYBRID] FAIL: $msg"
        $gateFailures.Add($msg)
        return $false
    }
    Push-Location $RepoRoot
    try {
        & cargo test --manifest-path rust\Cargo.toml -p oflo-kv | Out-Host
        if ($LASTEXITCODE -ne 0) {
            $msg = "oflo-kv CoW DeltaNet rollback test failed rc=$LASTEXITCODE"
            Write-Host "[HYBRID] FAIL: $msg"
            $gateFailures.Add($msg)
            return $false
        }
    } finally {
        Pop-Location
    }
    $rpc = Invoke-OfloBenchJson -BenchArgs (@('--mode', 'rpc-parity') + $modelArgs) -Tag 'RPC_PARITY'
    if ($null -eq $rpc) { return $false }
    $rpcDiv = [int](Get-JsonProp $rpc 'greedy_divergences' -1)
    if ($rpcDiv -ne 0) {
        $msg = "Loopback 2-stage oflo-rpc parity diverged: $rpcDiv"
        Write-Host "[HYBRID] FAIL: $msg"
        $gateFailures.Add($msg)
        return $false
    }
    Write-Host "[HYBRID] PASS: split_delta=$delta ssm_rollback=ok rpc_div=0"
    return $true
}

function Test-BenchGate {
    $modelArgs = Get-DefaultModelArgs
    $res = Invoke-OfloBenchJson -BenchArgs (@('--mode', 'suite') + $modelArgs) -Tag 'SUITE'
    if ($null -eq $res) { return $false }
    $spill = [double](Get-JsonProp $res 'wddm_nonlocal_delta_mib' -1.0)
    $dec = [double](Get-JsonProp $res 'decode_tps_median' 0.0)
    $pref = [double](Get-JsonProp $res 'prefill_tps_median' 0.0)
    $ttft = [double](Get-JsonProp $res 'ttft_ms_median' 0.0)
    $metrics.wddm_spill_mib = $spill
    $metrics.after_decode_tps = $dec
    $metrics.after_prefill_tps = $pref
    $metrics.after_ttft_ms = $ttft
    if ($spill -ne 0.0) {
        $msg = "WDDM zero-spill gate failed: NonLocalUsageDelta=$spill MiB"
        Write-Host "[BENCH] FAIL: $msg"
        $gateFailures.Add($msg)
        return $false
    }
    Write-Host "[BENCH] PASS: decode_tps=$dec prefill_tps=$pref ttft_ms=$ttft wddm_spill_mib=$spill"
    return $true
}

function Test-RegressionGate {
    Push-Location $RepoRoot
    $prevFlags = $env:RUSTFLAGS
    try {
        $env:RUSTFLAGS = '-D warnings'
        & cargo test --manifest-path rust\Cargo.toml --workspace | Out-Host
        $c1 = $LASTEXITCODE
        if ($null -eq $prevFlags) { Remove-Item Env:RUSTFLAGS -ErrorAction SilentlyContinue } else { $env:RUSTFLAGS = $prevFlags }
        & cargo clippy --manifest-path rust\Cargo.toml --workspace --all-targets -- -D warnings | Out-Host
        $c2 = $LASTEXITCODE
        & dotnet test local-aide\monitor\Tests\Oflo.Tests.csproj -c Release --nologo | Out-Host
        $c3 = $LASTEXITCODE
        & node --test test\offload-cli.test.mjs test\oflo-switch-engine.test.mjs | Out-Host
        $c4 = $LASTEXITCODE
        & powershell -NoProfile -ExecutionPolicy Bypass -File server-mode\tests\ServerMode.Tests.ps1 | Out-Host
        $c5 = $LASTEXITCODE
        $ok = ($c1 -eq 0) -and ($c2 -eq 0) -and ($c3 -eq 0) -and ($c4 -eq 0) -and ($c5 -eq 0)
        Write-Host "[REGRESSION] cargo_test=$c1 clippy=$c2 dotnet=$c3 node=$c4 ps_servermode=$c5"
        if (-not $ok) {
            $gateFailures.Add("Regression failed: cargo_test=$c1 clippy=$c2 dotnet=$c3 node=$c4 ps_servermode=$c5")
        }
        return $ok
    } finally {
        if ($null -eq $prevFlags) { Remove-Item Env:RUSTFLAGS -ErrorAction SilentlyContinue } else { $env:RUSTFLAGS = $prevFlags }
        Pop-Location
    }
}

if ($Mode -eq 'all' -or $Mode -eq 'ownership')  { $metrics.ownership_pass  = Test-OwnershipGate -PrefixesCsv $AllowedPrefixes -BeforeFile $BeforeDirtyFileList }
if ($Mode -eq 'all' -or $Mode -eq 'purity')     { $metrics.purity_pass     = Test-PurityGate }
if ($Mode -eq 'all' -or $Mode -eq 'repack')     { $metrics.repack_pass     = Test-RepackGate }
if ($Mode -eq 'all' -or $Mode -eq 'parity')     { $metrics.parity_pass     = Test-ParityGate }
if ($Mode -eq 'all' -or $Mode -eq 'hybrid')     { $metrics.hybrid_pass     = Test-HybridGate }
if ($Mode -eq 'all' -or $Mode -eq 'bench')      { $null                    = Test-BenchGate }
if ($Mode -eq 'all' -or $Mode -eq 'regression') { $metrics.regression_pass = Test-RegressionGate }

$improved = $true
if ($RequireImprovement) {
    $decOk = ($null -ne $metrics.after_decode_tps) -and ($metrics.after_decode_tps -ge $BeforeDecodeTps)
    $prefOk = ($null -ne $metrics.after_prefill_tps) -and ($metrics.after_prefill_tps -ge $BeforePrefillTps)
    $ttftOk = ($BeforeTtftMs -le 0.0) -or (($null -ne $metrics.after_ttft_ms) -and ($metrics.after_ttft_ms -le $BeforeTtftMs * 1.02))
    $anyBetter = (($null -ne $metrics.after_decode_tps) -and ($metrics.after_decode_tps -gt $BeforeDecodeTps)) -or
                 (($null -ne $metrics.after_prefill_tps) -and ($metrics.after_prefill_tps -gt $BeforePrefillTps)) -or
                 (($BeforeTtftMs -gt 0.0) -and ($null -ne $metrics.after_ttft_ms) -and ($metrics.after_ttft_ms -lt $BeforeTtftMs))
    $improved = ($decOk -and $prefOk -and $ttftOk -and $anyBetter)
    if (-not $improved) {
        $gateFailures.Add("RequireImprovement not met: before=($BeforeDecodeTps,$BeforePrefillTps,$BeforeTtftMs) after=($($metrics.after_decode_tps),$($metrics.after_prefill_tps),$($metrics.after_ttft_ms))")
    }
}

$verdict = if ($gateFailures.Count -eq 0) { 'KEEP' } else { 'REVERT' }
$commitSha = 'unknown'
Push-Location $RepoRoot
try {
    $shaOut = (git rev-parse --short HEAD 2>$null | Select-Object -First 1)
    if (-not [string]::IsNullOrWhiteSpace($shaOut)) { $commitSha = $shaOut.Trim() }
} finally {
    Pop-Location
}

if ($AppendDecision) {
    $dir = Split-Path -Parent $DecisionsTsv
    if (-not (Test-Path $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    if (-not (Test-Path $DecisionsTsv)) {
        $hdr = "wave`tslice_id`tagent_tier`towned_files`tbefore_decode_tps`tafter_decode_tps`tbefore_prefill_tps`tafter_prefill_tps`tbefore_ttft_ms`tafter_ttft_ms`tparity_l_inf`tgreedy_pass`twddm_spill_mib`tverdict`tcommit_sha"
        [System.IO.File]::WriteAllText($DecisionsTsv, "$hdr`n", [System.Text.UTF8Encoding]::new($false))
    }
    $fmt = { param($v) if ($null -eq $v) { 'NA' } else { "$v" } }
    $row = @(
        $Wave,
        $SliceId,
        $AgentTier,
        $(if ([string]::IsNullOrWhiteSpace($AllowedPrefixes)) { 'all' } else { $AllowedPrefixes }),
        (& $fmt $BeforeDecodeTps),
        (& $fmt $metrics.after_decode_tps),
        (& $fmt $BeforePrefillTps),
        (& $fmt $metrics.after_prefill_tps),
        (& $fmt $BeforeTtftMs),
        (& $fmt $metrics.after_ttft_ms),
        (& $fmt $metrics.parity_l_inf),
        (& $fmt $metrics.greedy_pass),
        (& $fmt $metrics.wddm_spill_mib),
        $verdict,
        $commitSha
    ) -join "`t"
    [System.IO.File]::AppendAllText($DecisionsTsv, "$row`n", [System.Text.UTF8Encoding]::new($false))
}

$summary = [ordered]@{
    verdict    = $verdict
    mode       = $Mode
    commit_sha = $commitSha
    metrics    = $metrics
    failures   = @($gateFailures)
}
Write-Output ($summary | ConvertTo-Json -Depth 6)

if ($verdict -ne 'KEEP') { exit 1 }
exit 0
