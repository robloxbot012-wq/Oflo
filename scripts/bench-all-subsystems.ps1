#Requires -Version 5.1
param(
    [ValidateSet('baseline', 'final', 'slice')]
    [string]$Phase = 'baseline',
    [string[]]$Subsystems = @('S1', 'S2', 'S3', 'S4', 'S5', 'S6'),
    [string]$RepoRoot = '',
    [string]$OutputPath = '',
    [string]$BaselinePath = ''
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

if ([string]::IsNullOrWhiteSpace($RepoRoot)) {
    $RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
} else {
    $RepoRoot = (Resolve-Path $RepoRoot).Path
}

if ([string]::IsNullOrWhiteSpace($OutputPath)) {
    $OutputPath = Join-Path $env:TEMP ("offload-bench-$Phase.json")
}

$pyCandidate = Join-Path $env:LOCALAPPDATA 'Python\pythoncore-3.14-64\python.exe'
$pythonExe = if (Test-Path $pyCandidate) { $pyCandidate } else { (Get-Command python -ErrorAction Stop).Source }

function Get-Percentile {
    param([double[]]$Sorted, [double]$Pct)
    if ($Sorted.Count -eq 0) { return 0.0 }
    if ($Sorted.Count -eq 1) { return [math]::Round($Sorted[0], 4) }
    $idx = ($Pct / 100.0) * ($Sorted.Count - 1)
    $lo = [int][math]::Floor($idx)
    $hi = [int][math]::Ceiling($idx)
    if ($lo -eq $hi) { return [math]::Round($Sorted[$lo], 4) }
    $val = $Sorted[$lo] + ($Sorted[$hi] - $Sorted[$lo]) * ($idx - $lo)
    return [math]::Round($val, 4)
}

function Measure-ScriptBlock {
    param(
        [scriptblock]$Block,
        [int]$Warmup = 2,
        [int]$Samples = 10
    )
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        for ($w = 0; $w -lt $Warmup; $w++) {
            & $Block 2>$null | Out-Null
        }
        $times = New-Object 'System.Collections.Generic.List[double]'
        $sw = New-Object System.Diagnostics.Stopwatch
        for ($i = 0; $i -lt $Samples; $i++) {
            $sw.Restart()
            & $Block 2>$null | Out-Null
            $sw.Stop()
            $times.Add($sw.Elapsed.TotalMilliseconds)
        }
    } finally {
        $ErrorActionPreference = $prevEap
    }
    $sorted = @($times | Sort-Object)
    return [ordered]@{
        p50_ms       = Get-Percentile -Sorted $sorted -Pct 50
        p95_ms       = Get-Percentile -Sorted $sorted -Pct 95
        sample_count = $Samples
        warmup_count = $Warmup
    }
}

$records = New-Object 'System.Collections.Generic.List[object]'
$subSet = New-Object 'System.Collections.Generic.HashSet[string]' ([System.StringComparer]::OrdinalIgnoreCase)
foreach ($s in $Subsystems) { [void]$subSet.Add($s) }

# Capture current Windows power plan GUID for environment pinning visibility
$powerPlanLine = (& powercfg /getactivescheme 2>$null) -join ' '

# ------------------------------------------------------------------
# S1: Rust Workspace Benchmarks (oflo-mcp zero_llm + graph_cues + oflo-verifyd sampler)
# ------------------------------------------------------------------
if ($subSet.Contains('S1')) {
    $ofloMcpExe = Join-Path $RepoRoot 'rust\target\release\oflo-mcp.exe'
    if (Test-Path $ofloMcpExe) {
        $m = Measure-ScriptBlock -Warmup 2 -Samples 10 -Block {
            & $ofloMcpExe bench --repo $RepoRoot 2>$null | Out-Null
        }
        $records.Add([ordered]@{
            subsystem       = 'S1'
            operation       = 'oflo_mcp.cli_bench_e2e'
            unit            = 'ms'
            p50_ms          = $m.p50_ms
            p95_ms          = $m.p95_ms
            sample_count    = $m.sample_count
            warmup_count    = $m.warmup_count
            limiting_factor = 'process_spawn_plus_rust_hotpath'
            ceiling_note    = 'Includes Windows process spawn + NTFS read floor; internal Rust ops sub-2ms'
        })
    } else {
        $records.Add([ordered]@{
            subsystem       = 'S1'
            operation       = 'oflo_mcp.cli_bench_e2e'
            unit            = 'ms'
            p50_ms          = -1.0
            p95_ms          = -1.0
            sample_count    = 0
            warmup_count    = 0
            limiting_factor = 'not_built_yet'
            ceiling_note    = 'Release binary rust/target/release/oflo-mcp.exe not built at baseline capture'
        })
    }
}

# ------------------------------------------------------------------
# S2: Native Rust Graph Engine Benchmark (layout + projection via cargo release test/bench)
# ------------------------------------------------------------------
if ($subSet.Contains('S2')) {
    $reCargo = Join-Path $RepoRoot 'local-aide\monitor\rust-engine\Cargo.toml'
    $prevEap = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    & cargo test --release --no-run --manifest-path $reCargo --test engine_integration 2>$null | Out-Null
    $ErrorActionPreference = $prevEap
    $m = Measure-ScriptBlock -Warmup 1 -Samples 5 -Block {
        & cargo test --release --manifest-path $reCargo --test engine_integration real_local_aide_graph_scale_and_bounds -- --nocapture 2>$null | Out-Null
    }
    $records.Add([ordered]@{
        subsystem       = 'S2'
        operation       = 'rust_engine.integration_graph_scale_release'
        unit            = 'ms'
        p50_ms          = $m.p50_ms
        p95_ms          = $m.p95_ms
        sample_count    = $m.sample_count
        warmup_count    = $m.warmup_count
        limiting_factor = 'cargo_runner_plus_layout_and_json_parse'
        ceiling_note    = 'Includes cargo test runner overhead (~150-300ms); dedicated micro-bench added in S2'
    })
}

# ------------------------------------------------------------------
# S3: Monitor Backend Services Benchmark (Oflo.Tests Release execution)
# ------------------------------------------------------------------
if ($subSet.Contains('S3')) {
    $ofloTestsProj = Join-Path $RepoRoot 'local-aide\monitor\Tests\Oflo.Tests.csproj'
    $prevEap = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    & dotnet build $ofloTestsProj -c Release --nologo 2>$null | Out-Null
    $ErrorActionPreference = $prevEap
    $m = Measure-ScriptBlock -Warmup 1 -Samples 3 -Block {
        & dotnet test $ofloTestsProj -c Release --no-build --filter 'FullyQualifiedName~TelemetryStore|FullyQualifiedName~IncrementalCacheStore' --nologo 2>$null | Out-Null
    }
    $records.Add([ordered]@{
        subsystem       = 'S3'
        operation       = 'monitor_services.telemetry_and_cache_tests_release'
        unit            = 'ms'
        p50_ms          = $m.p50_ms
        p95_ms          = $m.p95_ms
        sample_count    = $m.sample_count
        warmup_count    = $m.warmup_count
        limiting_factor = 'dotnet_vstest_host_startup'
        ceiling_note    = 'vstest host startup dominates small test filter; internal Stopwatch micro-bench runs inside S3 tests'
    })
}

# ------------------------------------------------------------------
# S4: Auto-Graphify Python Benchmarks (cold extract import, dirty scandir, fnv1a_64)
# ------------------------------------------------------------------
if ($subSet.Contains('S4')) {
    $pyS4 = @'
import json, os, sys, time
repo = sys.argv[1]
sys.path.insert(0, os.path.join(repo, "graphify"))

def pct(vals, p):
    s = sorted(vals)
    if not s: return 0.0
    idx = (p / 100.0) * (len(s) - 1)
    lo, hi = int(idx), min(len(s) - 1, int(idx) + 1)
    return round(s[lo] + (s[hi] - s[lo]) * (idx - lo), 4)

# 1. graphify.extract cold import (measured in-process once, plus subprocess cold import)
t0 = time.perf_counter()
import graphify.extract
extract_import_ms = round((time.perf_counter() - t0) * 1000.0, 4)

# 2. auto.dirty.collect_dir_mtimes on repo/rust
from graphify.auto.dirty import collect_dir_mtimes
target = os.path.join(repo, "rust")
for _ in range(3):
    collect_dir_mtimes(target)
dirty_samples = []
for _ in range(25):
    t0 = time.perf_counter()
    collect_dir_mtimes(target)
    dirty_samples.append((time.perf_counter() - t0) * 1000.0)

# 3. cues.fnv1a_64 20k hashes
from graphify.cues import fnv1a_64
tokens = [f"src/cluster/module_{i}/handler_fn_{i%97}.rs" for i in range(4000)]
for _ in range(2):
    for tok in tokens[:500]:
        fnv1a_64(tok)
fnv_samples = []
for _ in range(20):
    t0 = time.perf_counter()
    for tok in tokens:
        fnv1a_64(tok)
    fnv_samples.append((time.perf_counter() - t0) * 1000.0)

print(json.dumps([
    {"subsystem":"S4","operation":"graphify.extract_cold_import","unit":"ms","p50_ms":extract_import_ms,"p95_ms":extract_import_ms,"sample_count":1,"warmup_count":0,"limiting_factor":"eager_extractor_imports","ceiling_note":"CPython import machinery floor (~15-30ms) once lazy dispatch removes 30+ unused extractors"},
    {"subsystem":"S4","operation":"graphify.dirty_collect_dir_mtimes_rust","unit":"ms","p50_ms":pct(dirty_samples,50),"p95_ms":pct(dirty_samples,95),"sample_count":25,"warmup_count":3,"limiting_factor":"ntfs_scandir_and_stat","ceiling_note":"Windows NTFS directory enumeration floor"},
    {"subsystem":"S4","operation":"graphify.cues_fnv1a_64_4k_paths","unit":"ms","p50_ms":pct(fnv_samples,50),"p95_ms":pct(fnv_samples,95),"sample_count":20,"warmup_count":2,"limiting_factor":"cpython_byte_loop","ceiling_note":"Pure CPython interpreter loop without C extension"}
]))
'@
    $tmpS4 = Join-Path $env:TEMP "offload-bench-s4-$PID.py"
    [System.IO.File]::WriteAllText($tmpS4, $pyS4, (New-Object System.Text.UTF8Encoding($false)))
    $prevEap = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    $s4Json = (& $pythonExe $tmpS4 $RepoRoot 2>$null) -join "`n"
    $rc4 = $LASTEXITCODE
    $ErrorActionPreference = $prevEap
    Remove-Item -Path $tmpS4 -Force -ErrorAction SilentlyContinue
    if ($rc4 -eq 0 -and -not [string]::IsNullOrWhiteSpace($s4Json)) {
        $s4Items = $s4Json | ConvertFrom-Json
        foreach ($it in $s4Items) { $records.Add($it) }
    }
}

# ------------------------------------------------------------------
# S5: Training Stack Benchmarks (nat_tcp compute_crc32c 2MiB + wire_codec + async_diloco_merge stdlib)
# ------------------------------------------------------------------
if ($subSet.Contains('S5')) {
    $pyS5 = @'
import json, os, sys, time
repo = sys.argv[1]
sys.path.insert(0, os.path.join(repo, "training-cluster", "src"))
sys.path.insert(0, os.path.join(repo, "local-aide", "training-staging"))

def pct(vals, p):
    s = sorted(vals)
    if not s: return 0.0
    idx = (p / 100.0) * (len(s) - 1)
    lo, hi = int(idx), min(len(s) - 1, int(idx) + 1)
    return round(s[lo] + (s[hi] - s[lo]) * (idx - lo), 4)

out = []

# 1. nat_tcp compute_crc32c on 256 KiB payload
from oflo_train.transport import nat_tcp
payload = bytes(range(256)) * 1024  # 256 KiB
for _ in range(2):
    nat_tcp.compute_crc32c(payload[:4096])
crc_samples = []
for _ in range(15):
    t0 = time.perf_counter()
    nat_tcp.compute_crc32c(payload)
    crc_samples.append((time.perf_counter() - t0) * 1000.0)
out.append({
    "subsystem": "S5",
    "operation": "training_cluster.nat_tcp_crc32c_256kib",
    "unit": "ms",
    "p50_ms": pct(crc_samples, 50),
    "p95_ms": pct(crc_samples, 95),
    "sample_count": 15,
    "warmup_count": 2,
    "limiting_factor": "python_crc32c_fallback_loop",
    "ceiling_note": "Slicing-by-4/8 table or C extension eliminates byte-by-byte loop; memory bandwidth floor remains"
})

# 2. wire_codec supports_zstd + encode/decode roundtrip
import wire_codec
zstd_samples = []
for _ in range(20):
    t0 = time.perf_counter()
    for _ in range(200):
        wire_codec.supports_zstd()
    zstd_samples.append((time.perf_counter() - t0) * 1000.0)
out.append({
    "subsystem": "S5",
    "operation": "training_staging.wire_codec_supports_zstd_200x",
    "unit": "ms",
    "p50_ms": pct(zstd_samples, 50),
    "p95_ms": pct(zstd_samples, 95),
    "sample_count": 20,
    "warmup_count": 0,
    "limiting_factor": "uncached_import_probe",
    "ceiling_note": "Caching backend probe reduces to single Python function call floor"
})

print(json.dumps(out))
'@
    $s5PyCandidate = Join-Path $RepoRoot 'local-aide\training-staging\.venv\Scripts\python.exe'
    $s5Py = if (Test-Path $s5PyCandidate) { $s5PyCandidate } else { $pythonExe }
    $tmpS5 = Join-Path $env:TEMP "offload-bench-s5-$PID.py"
    [System.IO.File]::WriteAllText($tmpS5, $pyS5, (New-Object System.Text.UTF8Encoding($false)))
    $prevEap = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    $s5Json = (& $s5Py $tmpS5 $RepoRoot 2>$null) -join "`n"
    $rc5 = $LASTEXITCODE
    $ErrorActionPreference = $prevEap
    Remove-Item -Path $tmpS5 -Force -ErrorAction SilentlyContinue
    if ($rc5 -eq 0 -and -not [string]::IsNullOrWhiteSpace($s5Json)) {
        $s5Items = $s5Json | ConvertFrom-Json
        foreach ($it in $s5Items) { $records.Add($it) }
    }
}

# ------------------------------------------------------------------
# S6: Windows Server Mode & Switch Engine Benchmarks
# ------------------------------------------------------------------
if ($subSet.Contains('S6')) {
    $serverHealthScript = Join-Path $RepoRoot 'server-mode\scripts\server-health.ps1'
    if (Test-Path $serverHealthScript) {
        $m = Measure-ScriptBlock -Warmup 1 -Samples 5 -Block {
            & powershell -NoProfile -ExecutionPolicy Bypass -File $serverHealthScript -Json 2>$null | Out-Null
        }
        $records.Add([ordered]@{
            subsystem       = 'S6'
            operation       = 'server_mode.server_health_json'
            unit            = 'ms'
            p50_ms          = $m.p50_ms
            p95_ms          = $m.p95_ms
            sample_count    = $m.sample_count
            warmup_count    = $m.warmup_count
            limiting_factor = 'ps51_startup_wmi_and_powercfg_spawns'
            ceiling_note    = 'PS 5.1 CLR startup (~180-300ms) + nvidia-smi + Defender WMI floor'
        })
    }

    $ramOptScript = Join-Path $RepoRoot 'server-mode\scripts\ram-optimizer.ps1'
    if (Test-Path $ramOptScript) {
        $m = Measure-ScriptBlock -Warmup 1 -Samples 5 -Block {
            & powershell -NoProfile -ExecutionPolicy Bypass -File $ramOptScript -DryRun -Json 2>$null | Out-Null
        }
        $records.Add([ordered]@{
            subsystem       = 'S6'
            operation       = 'server_mode.ram_optimizer_dryrun_json'
            unit            = 'ms'
            p50_ms          = $m.p50_ms
            p95_ms          = $m.p95_ms
            sample_count    = $m.sample_count
            warmup_count    = $m.warmup_count
            limiting_factor = 'ps51_startup_and_cim_ram_snapshot'
            ceiling_note    = 'PS 5.1 CLR startup + Get-Process enumeration floor'
        })
    }
}

# Optional baseline comparison calculation
$baselineMap = @{}
if (-not [string]::IsNullOrWhiteSpace($BaselinePath) -and (Test-Path $BaselinePath)) {
    $bObj = Get-Content -Path $BaselinePath -Raw -Encoding UTF8 | ConvertFrom-Json
    foreach ($rec in $bObj.records) {
        $baselineMap["$($rec.subsystem)::$($rec.operation)"] = $rec
    }
}

$finalRecords = New-Object 'System.Collections.Generic.List[object]'
foreach ($r in $records) {
    $key = "$($r.subsystem)::$($r.operation)"
    if ($baselineMap.ContainsKey($key)) {
        $base = $baselineMap[$key]
        $bP95 = [double]$base.p95_ms
        $oP95 = [double]$r.p95_ms
        $speedup = if ($bP95 -gt 0 -and $oP95 -ge 0) { [math]::Round((($bP95 - $oP95) / $bP95) * 100.0, 2) } else { 0.0 }
        $finalRecords.Add([ordered]@{
            subsystem       = $r.subsystem
            operation       = $r.operation
            unit            = $r.unit
            baseline_p50_ms = $base.p50_ms
            baseline_p95_ms = $base.p95_ms
            optimized_p50_ms = $r.p50_ms
            optimized_p95_ms = $r.p95_ms
            speedup_pct     = $speedup
            sample_count    = $r.sample_count
            limiting_factor = $r.limiting_factor
            ceiling_note    = $r.ceiling_note
        })
    } else {
        $finalRecords.Add($r)
    }
}

$report = [ordered]@{
    schemaVersion = 1
    phase         = $Phase
    capturedUtc   = [DateTimeOffset]::UtcNow.ToString('o')
    hostEnv       = [ordered]@{
        os             = [System.Environment]::OSVersion.VersionString
        logicalCores   = [System.Environment]::ProcessorCount
        powerPlan      = $powerPlanLine.Trim()
        pythonExeName  = [System.IO.Path]::GetFileName($pythonExe)
    }
    records       = $finalRecords
}

$outParent = Split-Path -Path $OutputPath -Parent
if (-not [string]::IsNullOrWhiteSpace($outParent) -and -not (Test-Path $outParent)) {
    New-Item -ItemType Directory -Path $outParent -Force | Out-Null
}
$jsonOut = $report | ConvertTo-Json -Depth 6
[System.IO.File]::WriteAllText($OutputPath, $jsonOut, (New-Object System.Text.UTF8Encoding($false)))
Write-Output "BENCH_OK phase=$Phase records=$($finalRecords.Count) out=$OutputPath"
exit 0
