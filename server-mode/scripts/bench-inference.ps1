#Requires -Version 5.1
<#
.SYNOPSIS
    Zero-dependency pure PowerShell 5.1 inference throughput benchmark for OpenAI / llama-server endpoints.
    Runs discarded warmup + N timed uncached-prefill & decode trials and emits JSON stats.
#>
[CmdletBinding()]
param(
    [string]$Endpoint = 'http://127.0.0.1:11434',
    [string]$Model = 'qwen4-35b-a3b:iq4xs',
    [string]$Label = 'ps-bench',
    [int]$Warmup = 2,
    [int]$Trials = 5,
    [int]$MaxTokens = 128,
    [string]$OutPath
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$scriptRoot = Split-Path -Parent $PSScriptRoot
Import-Module (Join-Path $scriptRoot 'lib\ServerMode.Core.psm1') -Force -DisableNameChecking

function Get-Median {
    param([double[]]$Values)
    if ($null -eq $Values -or $Values.Count -eq 0) { return 0.0 }
    $sorted = @($Values | Sort-Object)
    $mid = [int][math]::Floor($sorted.Count / 2)
    if ($sorted.Count % 2 -eq 1) { return [math]::Round($sorted[$mid], 2) }
    return [math]::Round(($sorted[$mid - 1] + $sorted[$mid]) / 2.0, 2)
}

function Invoke-ChatTrial {
    param([string]$SystemPrompt, [string]$UserPrompt, [int]$Tokens, [bool]$CachePrompt)
    $url = "$($Endpoint.TrimEnd('/'))/v1/chat/completions"
    $body = @{
        model               = $Model
        messages            = @(
            @{ role = 'system'; content = $SystemPrompt },
            @{ role = 'user';   content = $UserPrompt }
        )
        stream              = $false
        max_tokens          = $Tokens
        temperature         = 0
        seed                = 42
        cache_prompt        = $CachePrompt
        chat_template_kwargs = @{ enable_thinking = $false }
    } | ConvertTo-Json -Depth 6

    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $resp = Invoke-RestMethod -Uri $url -Method Post -ContentType 'application/json' -Body $body -TimeoutSec 120
    $sw.Stop()
    $t = $resp.timings
    $evalN = if ($t -and $null -ne $t.predicted_n) { [int]$t.predicted_n } else { [int]$resp.usage.completion_tokens }
    $genTps = if ($t -and $null -ne $t.predicted_per_second) { [double]$t.predicted_per_second } elseif ($evalN -gt 0) { $evalN / ($sw.Elapsed.TotalSeconds) } else { 0.0 }
    $ppTps = if ($t -and $null -ne $t.prompt_per_second) { [double]$t.prompt_per_second } else { 0.0 }
    $cachedN = if ($t -and $null -ne $t.cache_n) { [int]$t.cache_n } else { 0 }
    return [ordered]@{
        wallMs       = [math]::Round($sw.Elapsed.TotalMilliseconds, 2)
        evalTokens   = $evalN
        cachedTokens = $cachedN
        genTps       = [math]::Round($genTps, 2)
        ppTps        = [math]::Round($ppTps, 2)
    }
}

for ($w = 1; $w -le $Warmup; $w++) {
    try { $null = Invoke-ChatTrial -SystemPrompt 'Warmup.' -UserPrompt "Warmup ${w}: reply ok." -Tokens 16 -CachePrompt $false } catch {}
}

$longBlocks = (1..35 | ForEach-Object { "[Block-$_] service_$_ validates invariants, tracks token latency, and enforces idempotent retry semantics." }) -join ' '
$ppTrials = @()
$ppErrors = 0
$nonceBase = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()
for ($i = 1; $i -le $Trials; $i++) {
    try {
        $ppTrials += Invoke-ChatTrial -SystemPrompt "[NONCE-$nonceBase-$i] $longBlocks" -UserPrompt "Summarize block 1 in one sentence." -Tokens 24 -CachePrompt $false
    } catch { $ppErrors++ }
}

$genTrials = @()
$genErrors = 0
for ($i = 1; $i -le $Trials; $i++) {
    try {
        $genTrials += Invoke-ChatTrial -SystemPrompt 'Be concise and technically accurate.' -UserPrompt "Trial ${i}: Explain in ~100 words how lock-free ring buffers prevent producer-consumer races." -Tokens $MaxTokens -CachePrompt $false
    } catch { $genErrors++ }
}

$ppVals = @($ppTrials | ForEach-Object { [double]$_['ppTps'] } | Where-Object { $_ -gt 0 })
$genVals = @($genTrials | ForEach-Object { [double]$_['genTps'] } | Where-Object { $_ -gt 0 })

$report = [ordered]@{
    schemaVersion   = 2
    tsUtc           = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
    label           = $Label
    endpoint        = $Endpoint
    model           = $Model
    warmupDiscarded = $Warmup
    trials          = $Trials
    uncachedPrefill = [ordered]@{
        errors       = $ppErrors
        medianPpTps  = Get-Median $ppVals
        minPpTps     = if ($ppVals.Count -gt 0) { [math]::Round(($ppVals | Measure-Object -Minimum).Minimum, 2) } else { 0 }
        maxPpTps     = if ($ppVals.Count -gt 0) { [math]::Round(($ppVals | Measure-Object -Maximum).Maximum, 2) } else { 0 }
    }
    singleSlotDecode = [ordered]@{
        errors       = $genErrors
        medianGenTps = Get-Median $genVals
        minGenTps    = if ($genVals.Count -gt 0) { [math]::Round(($genVals | Measure-Object -Minimum).Minimum, 2) } else { 0 }
        maxGenTps    = if ($genVals.Count -gt 0) { [math]::Round(($genVals | Measure-Object -Maximum).Maximum, 2) } else { 0 }
    }
}

if ($OutPath) { Write-AtomicJson -Path $OutPath -Object $report }
Write-Output ($report | ConvertTo-Json -Depth 8)
