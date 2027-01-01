#Requires -Version 5.1
<#
.SYNOPSIS
    Honest Token-Savings Dashboard for Local-Aide (TelemetryRecordV2/V3 / state/telemetry.jsonl).
    Strips UTF-8 BOM, opens with FileShare.ReadWrite, computes honest netCloudTokensSaved
    broken down by tier (zero-llm, local-llm, cache-hit, legacy-v1), and excludes error,
    fallback, plugin overhead, routing/triage modes, and synthetic (LOCAL_AIDE_TEST=1) records.
#>
[CmdletBinding()]
param(
    [string]$StateDir = "",
    [switch]$Json
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Resolve-StatsStateDir {
    param([string]$Explicit)
    if (-not [string]::IsNullOrWhiteSpace($Explicit)) { return $Explicit }
    if (-not [string]::IsNullOrWhiteSpace($env:LOCAL_AIDE_STATE_DIR)) { return $env:LOCAL_AIDE_STATE_DIR }
    $localState = Join-Path $PSScriptRoot 'state'
    if (Test-Path -LiteralPath (Join-Path $localState 'telemetry.jsonl')) { return $localState }
    $userState = Join-Path $env:USERPROFILE 'local-aide\state'
    if (Test-Path -LiteralPath (Join-Path $userState 'telemetry.jsonl')) { return $userState }
    if (Test-Path -LiteralPath $userState) { return $userState }
    return $localState
}

function Read-LinesSharedUtf8 {
    param([string]$Path)
    $list = New-Object 'System.Collections.Generic.List[string]'
    if (-not (Test-Path -LiteralPath $Path)) { return $list }
    $fs = [System.IO.File]::Open($Path, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::ReadWrite)
    try {
        $sr = New-Object System.IO.StreamReader($fs, [System.Text.Encoding]::UTF8, $true)
        try {
            while (-not $sr.EndOfStream) {
                $line = $sr.ReadLine()
                if ($null -eq $line) { continue }
                $clean = $line.TrimStart([char]0xFEFF).Trim()
                if (-not [string]::IsNullOrWhiteSpace($clean)) {
                    [void]$list.Add($clean)
                }
            }
        } finally {
            $sr.Dispose()
        }
    } finally {
        $fs.Dispose()
    }
    return $list
}

function Get-PropValue {
    param($Obj, [string]$Name, $Default = $null)
    if ($null -eq $Obj) { return $Default }
    $p = $Obj.PSObject.Properties[$Name]
    if ($null -eq $p -or $null -eq $p.Value) { return $Default }
    return $p.Value
}

$resolvedState = Resolve-StatsStateDir -Explicit $StateDir
$telemetryPath = Join-Path $resolvedState 'telemetry.jsonl'

if (-not (Test-Path -LiteralPath $telemetryPath)) {
    if ($Json) {
        Write-Output (@{
            ok = $true
            stateDir = $resolvedState
            telemetryPath = $telemetryPath
            found = $false
            eligibleCalls = 0
            netCloudTokensSaved = 0
            tiers = @{}
            modes = @{}
            excluded = @{ errorsOrFallbacks = 0; synthetic = 0; pluginOverhead = 0; parseErrors = 0 }
        } | ConvertTo-Json -Depth 8)
    } else {
        Write-Host "No telemetry.jsonl found yet at $telemetryPath"
    }
    exit 0
}

$lines = Read-LinesSharedUtf8 -Path $telemetryPath

$eligibleCalls = 0
$cacheHits = 0
$v2Records = 0
$v1Records = 0
$totalNetSaved = 0L
$totalUniqueCtx = 0L
$totalCompletion = 0L
$totalReturnedCloud = 0L
$totalRawPrompt = 0L
$totalCachedKv = 0L

$excludedErrors = 0
$excludedSynthetic = 0
$excludedOverhead = 0
$parseErrors = 0

$byTier = [ordered]@{}
$byMode = @{}

$badStatusNeedles = @('error', 'fail', 'fallback', 'timeout', 'cancel', 'escalat', 'oscillat', 'stopped', 'bypass', 'skipped', 'abort')
$overheadModes = @(
    'prompt-translator', 'prompt_translator', 'route', 'routing', 'triage', 'triage-direct', 'triage_direct',
    'triage-decision', 'triage_decision', 'hook-triage', 'hook_triage', 'classify', 'calibration',
    'health-probe', 'health_probe', 'auto-route', 'auto_route', 'project_guide', 'project-guide',
    'graphify-enrich', 'graphify_enrich', 'cues-enrich', 'cues_enrich', 'cues-sidecar', 'cues_sidecar',
    'graphify-index', 'graphify_index', 'session-track', 'session_track', 'self-test', 'self_test',
    'bench', 'eval-ab', 'eval_ab'
)
$zeroLlmModes = @('skeleton', 'repomap', 'read_smart', 'deterministic', 'graphify_query', 'exact_patch', 'apply_patch_exact')

foreach ($rawLine in $lines) {
    $rec = $null
    try {
        $rec = $rawLine | ConvertFrom-Json
    } catch {
        $parseErrors++
        continue
    }
    if ($null -eq $rec) { continue }

    $isSynthetic = [bool](Get-PropValue $rec 'synthetic' $false)
    if ($isSynthetic) {
        $excludedSynthetic++
        continue
    }

    $mode = [string](Get-PropValue $rec 'mode' 'unknown')
    $modeLow = $mode.Trim().ToLowerInvariant()
    $modelLow = ([string](Get-PropValue $rec 'model' '')).Trim().ToLowerInvariant()
    $pluginOverhead = [bool](Get-PropValue $rec 'pluginOverhead' $false)
    if ($pluginOverhead -or ($overheadModes -contains $modeLow) -or ($modelLow -eq 'triage-direct')) {
        $excludedOverhead++
        continue
    }

    $status = ([string](Get-PropValue $rec 'status' 'done')).Trim().ToLowerInvariant()
    $isBadStatus = $false
    foreach ($needle in $badStatusNeedles) {
        if ($status.Contains($needle)) { $isBadStatus = $true; break }
    }
    if ($isBadStatus) {
        $excludedErrors++
        continue
    }

    $schemaVer = [int](Get-PropValue $rec 'schemaVersion' 1)
    $isCacheHit = [bool](Get-PropValue $rec 'cacheHit' $false)
    $promptTok = [long](Get-PropValue $rec 'promptTokens' 0L)
    $rawPromptTok = [long](Get-PropValue $rec 'rawPromptTokens' $promptTok)
    $cachedKvTok = [long](Get-PropValue $rec 'cachedKvTokens' 0L)
    $compTok = [long](Get-PropValue $rec 'completionTokens' 0L)
    $returnedProp = Get-PropValue $rec 'returnedCloudTokens' $null
    $returnedTok = if ($null -ne $returnedProp) { [long]$returnedProp } else { $compTok }

    $uniqueProp = Get-PropValue $rec 'uniqueContextTokens' $null
    $uniqueTok = if ($null -ne $uniqueProp) {
        [long]$uniqueProp
    } else {
        [Math]::Max(0L, $rawPromptTok - $cachedKvTok)
    }

    $netProp = Get-PropValue $rec 'netCloudTokensSaved' $null
    $hasV2 = ($schemaVer -ge 2) -or ($null -ne $uniqueProp) -or ($null -ne $returnedProp) -or ($null -ne (Get-PropValue $rec 'rawPromptTokens' $null)) -or ($null -ne (Get-PropValue $rec 'cachedKvTokens' $null))
    if ($null -ne $netProp) {
        $netSaved = [Math]::Max(0L, [long]$netProp)
        $v2Records++
    } elseif ($hasV2) {
        $netSaved = [Math]::Max(0L, $uniqueTok - $returnedTok)
        $v2Records++
    } else {
        $netSaved = [Math]::Max(0L, $promptTok - $compTok)
        $v1Records++
    }

    $tierProp = [string](Get-PropValue $rec 'tier' '')
    $tier = if (-not [string]::IsNullOrWhiteSpace($tierProp)) {
        $tierProp.Trim().ToLowerInvariant()
    } elseif ($isCacheHit) {
        'cache-hit'
    } elseif ($zeroLlmModes -contains $modeLow) {
        'zero-llm'
    } elseif ($schemaVer -lt 2) {
        'legacy-v1'
    } else {
        'local-llm'
    }

    $eligibleCalls++
    if ($isCacheHit -or $tier -eq 'cache-hit') { $cacheHits++ }
    $totalNetSaved += $netSaved
    $totalUniqueCtx += $uniqueTok
    $totalCompletion += $compTok
    $totalReturnedCloud += $returnedTok
    $totalRawPrompt += $rawPromptTok
    $totalCachedKv += $cachedKvTok

    if (-not $byTier.Contains($tier)) {
        $byTier[$tier] = [ordered]@{ calls = 0; netCloudTokensSaved = 0L; uniqueContextTokens = 0L; returnedCloudTokens = 0L }
    }
    $byTier[$tier]['calls']++
    $byTier[$tier]['netCloudTokensSaved'] += $netSaved
    $byTier[$tier]['uniqueContextTokens'] += $uniqueTok
    $byTier[$tier]['returnedCloudTokens'] += $returnedTok

    if (-not $byMode.ContainsKey($mode)) {
        $byMode[$mode] = [ordered]@{ calls = 0; netCloudTokensSaved = 0L; returnedCloudTokens = 0L }
    }
    $byMode[$mode]['calls']++
    $byMode[$mode]['netCloudTokensSaved'] += $netSaved
    $byMode[$mode]['returnedCloudTokens'] += $returnedTok
}

$hitRate = if ($eligibleCalls -gt 0) { [Math]::Round(($cacheHits / $eligibleCalls) * 100.0, 1) } else { 0.0 }

# Circuit breaker snapshot
$cbSummary = $null
$cbPath = Join-Path $resolvedState 'circuit-breaker.json'
if (Test-Path -LiteralPath $cbPath) {
    try {
        $cbRaw = [System.IO.File]::ReadAllText($cbPath, [System.Text.Encoding]::UTF8).TrimStart([char]0xFEFF)
        $cb = $cbRaw | ConvertFrom-Json
        $nowMs = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()
        $openUntil = [long](Get-PropValue $cb 'openUntilMs' 0L)
        $remSec = [Math]::Max(0, [int][Math]::Ceiling(($openUntil - $nowMs) / 1000.0))
        $cbSummary = if ($remSec -gt 0) {
            "OPEN (${remSec}s left — $(Get-PropValue $cb 'lastError' ''))"
        } else {
            "CLOSED (consecutive failures: $(Get-PropValue $cb 'consecutiveFailures' 0))"
        }
    } catch {}
}

# Tool-cache archive summary
$toolCacheDir = Join-Path $resolvedState 'tool-cache'
$toolCacheCount = 0
$toolCacheBytes = 0L
if (Test-Path -LiteralPath $toolCacheDir) {
    $tcFiles = @(Get-ChildItem -LiteralPath $toolCacheDir -Filter '*.log' -File -ErrorAction SilentlyContinue)
    $toolCacheCount = $tcFiles.Count
    foreach ($f in $tcFiles) { $toolCacheBytes += $f.Length }
}
$toolCacheKB = [Math]::Round($toolCacheBytes / 1024.0, 1)

# Hook blocks summary
$blocksPath = Join-Path $resolvedState 'hook-blocks.jsonl'
$blockTotal = 0
$overwriteCount = 0
$denyCount = 0
$byHook = @{}
if (Test-Path -LiteralPath $blocksPath) {
    $blockLines = Read-LinesSharedUtf8 -Path $blocksPath
    $blockTotal = $blockLines.Count
    foreach ($bl in $blockLines) {
        try {
            $b = $bl | ConvertFrom-Json
            $hName = [string](Get-PropValue $b 'hook' 'unknown')
            $plat = [string](Get-PropValue $b 'platform' 'unknown')
            $k = "$hName/$plat"
            if (-not $byHook.ContainsKey($k)) { $byHook[$k] = 0 }
            $byHook[$k]++
            if ($hName -like '*-overwrite') { $overwriteCount++ } else { $denyCount++ }
        } catch {}
    }
}

if ($Json) {
    Write-Output ([ordered]@{
        ok                  = $true
        stateDir            = $resolvedState
        telemetryPath       = $telemetryPath
        found               = $true
        eligibleCalls       = $eligibleCalls
        v2Records           = $v2Records
        v1Records           = $v1Records
        cacheHits           = $cacheHits
        cacheHitRatePct     = $hitRate
        netCloudTokensSaved = $totalNetSaved
        uniqueContextTokens = $totalUniqueCtx
        completionTokens    = $totalCompletion
        returnedCloudTokens = $totalReturnedCloud
        rawPromptTokens     = $totalRawPrompt
        cachedKvTokens      = $totalCachedKv
        tiers               = $byTier
        modes               = $byMode
        excluded            = [ordered]@{
            errorsOrFallbacks = $excludedErrors
            synthetic         = $excludedSynthetic
            pluginOverhead    = $excludedOverhead
            parseErrors       = $parseErrors
        }
        circuitBreaker      = $cbSummary
        toolCache           = [ordered]@{ files = $toolCacheCount; kb = $toolCacheKB }
        hookEvents          = [ordered]@{ total = $blockTotal; denies = $denyCount; overwrites = $overwriteCount; byHook = $byHook }
    } | ConvertTo-Json -Depth 10)
    exit 0
}

Write-Host "=== Local-Aide Honest Token-Savings Dashboard (Telemetry v2/v3) ==="
Write-Host "Telemetry file    : $telemetryPath"
Write-Host "Eligible calls    : $eligibleCalls (v2/v3: $v2Records, legacy v1: $v1Records | Cache hits: $cacheHits, $hitRate%)"
Write-Host "Net cloud saved   : $totalNetSaved tokens (uniqueCtx: $totalUniqueCtx - returnedToCloud: $totalReturnedCloud)"
Write-Host "Raw / KV cached   : rawPrompt=$totalRawPrompt, cachedKv=$totalCachedKv"
Write-Host "Excluded records  : errors/fallbacks=$excludedErrors, overhead=$excludedOverhead, synthetic=$excludedSynthetic, malformed=$parseErrors"
Write-Host ""
Write-Host "Breakdown by tier:"
foreach ($kv in ($byTier.GetEnumerator() | Sort-Object { $_.Value['netCloudTokensSaved'] } -Descending)) {
    Write-Host ("  {0,-14} calls={1,-6} netSaved={2,-10} uniqueCtx={3,-10} returnedCloud={4}" -f $kv.Key, $kv.Value['calls'], $kv.Value['netCloudTokensSaved'], $kv.Value['uniqueContextTokens'], $kv.Value['returnedCloudTokens'])
}
Write-Host ""
Write-Host "Breakdown by mode:"
foreach ($kv in ($byMode.GetEnumerator() | Sort-Object { $_.Value['netCloudTokensSaved'] } -Descending)) {
    Write-Host ("  {0,-24} calls={1,-6} netSaved={2,-10} returnedCloud={3}" -f $kv.Key, $kv.Value['calls'], $kv.Value['netCloudTokensSaved'], $kv.Value['returnedCloudTokens'])
}
if ($cbSummary) {
    Write-Host ""
    Write-Host "Circuit breaker   : $cbSummary"
}
Write-Host ""
Write-Host "Tool-cache archive: $toolCacheCount files (${toolCacheKB} KB in state\tool-cache)"
if ($blockTotal -gt 0) {
    Write-Host "Hook events logged: $blockTotal ($denyCount denials, $overwriteCount silent overwrites)"
    foreach ($kv in ($byHook.GetEnumerator() | Sort-Object Value -Descending)) {
        Write-Host ("  {0,-28} {1}" -f $kv.Key, $kv.Value)
    }
}
