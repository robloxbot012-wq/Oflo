# Cleanup obsolete merged GGUFs, temp dirs, rejected adapters, and non-live Qwen4 Ollama tags
param(
    [string]$ConfigPath = 'A:\qwen4-lora\config.json',
    [int]$KeepPromotedPeftCount = 1,
    [int]$KeepRejectedCount = -1,
    [string]$OllamaUrl = 'http://127.0.0.1:11434',
    [string[]]$PreserveVersions = @(),
    [switch]$CleanDownloadedData,
    [switch]$PruneUnpromoted
)
$ErrorActionPreference = 'Stop'

$cfg = Get-Content -LiteralPath $ConfigPath -Raw -Encoding UTF8 | ConvertFrom-Json
$liveTag = [string]$cfg.ollama_live_tag
$adaptersDir = [string]$cfg.adapters_dir
$cWarnGb = if ($cfg.c_drive_warn_free_gb) { [double]$cfg.c_drive_warn_free_gb } else { 40.0 }
if ($KeepRejectedCount -lt 0) {
    $KeepRejectedCount = if ($null -ne $cfg.keep_rejected_count) { [int]$cfg.keep_rejected_count } else { 0 }
}
try {
    $cFreeGb = [math]::Round((Get-PSDrive -Name C -ErrorAction Stop).Free / 1GB, 1)
    if ($cFreeGb -lt $cWarnGb) {
        Write-Output ("DISK_WARN LOW_DISK (C:\): {0:N1} GB free < {1:N1} GB threshold (existing Ollama blobs left untouched)." -f $cFreeGb, $cWarnGb)
    }
} catch {}
$freedBytes = [long]0

function Remove-FileCounted([string]$Path) {
    if (Test-Path -LiteralPath $Path) {
        $item = Get-Item -LiteralPath $Path -Force -ErrorAction SilentlyContinue
        if ($item -and -not $item.PSIsContainer) {
            $script:freedBytes += $item.Length
            Remove-Item -LiteralPath $Path -Force -ErrorAction SilentlyContinue
        }
    }
}

function Remove-DirCounted([string]$DirPath) {
    if (Test-Path -LiteralPath $DirPath) {
        $sz = (Get-ChildItem -LiteralPath $DirPath -Recurse -File -Force -ErrorAction SilentlyContinue | Measure-Object Length -Sum).Sum
        if ($sz) { $script:freedBytes += [long]$sz }
        Remove-Item -LiteralPath $DirPath -Recurse -Force -ErrorAction SilentlyContinue
    }
}

# 1. Verify base backups & hardlinks exist BEFORE removing any Ollama -base tag
$fitShard1 = Join-Path $env:USERPROFILE 'qwen4-fit\Qwen4-35B-A3B-DMix-IQ4_XS-00001-of-00002.gguf'
$fitShard2 = Join-Path $env:USERPROFILE 'qwen4-fit\Qwen4-35B-A3B-DMix-IQ4_XS-00002-of-00002.gguf'
$coldShard1 = 'A:\qwen4-lora\base-gguf\Qwen4-35B-A3B-DMix-IQ4_XS-00001-of-00002.gguf'
if (-not ((Test-Path -LiteralPath $fitShard1) -and (Test-Path -LiteralPath $fitShard2) -and (Test-Path -LiteralPath $coldShard1))) {
    throw "Safety abort: base GGUF shards in qwen4-fit or A:\qwen4-lora\base-gguf are missing!"
}

# 2. Delete all large merged *.gguf shards (>100 MB) inside adapters\*
if (Test-Path -LiteralPath $adaptersDir) {
    Get-ChildItem -LiteralPath $adaptersDir -Recurse -File -Filter '*.gguf' -ErrorAction SilentlyContinue | Where-Object { $_.Length -gt 100MB } | ForEach-Object {
        Write-Output ("Removing merged GGUF shard: {0} ({1:N2} GB)" -f $_.FullName, ($_.Length / 1GB))
        $freedBytes += $_.Length
        Remove-Item -LiteralPath $_.FullName -Force -ErrorAction SilentlyContinue
    }

    # Remove _checkpoints, _offload contents
    foreach ($sub in @('_checkpoints', '_offload')) {
        $p = Join-Path $adaptersDir $sub
        if (Test-Path -LiteralPath $p) {
            Remove-DirCounted $p
        }
    }

    # Prune promoted versions using ONLY active-model.json + promoted.ok; never rewrite latest.txt here
    $activeVer = ''
    $activeModelFile = if ($cfg.active_model_file) { [string]$cfg.active_model_file } else { 'A:\qwen4-lora\state\active-model.json' }
    if (Test-Path -LiteralPath $activeModelFile) {
        try {
            $am = Get-Content -LiteralPath $activeModelFile -Raw -Encoding UTF8 | ConvertFrom-Json
            if ($am.version -and ($am.version -match '^v\d+$')) { $activeVer = [string]$am.version }
        } catch {}
    }
    $preserveSet = New-Object System.Collections.Generic.HashSet[string]
    foreach ($pv in $PreserveVersions) { if ($pv) { [void]$preserveSet.Add([string]$pv) } }
    $verDirs = Get-ChildItem -LiteralPath $adaptersDir -Directory -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -match '^v\d+$' } |
        Sort-Object { [int]($_.Name -replace '^v','') } -Descending
    $keptPromoted = New-Object System.Collections.Generic.List[string]
    foreach ($vd in $verDirs) {
        $ver = $vd.Name
        $hasOk = Test-Path -LiteralPath (Join-Path $vd.FullName 'promoted.ok')
        $isActive = ($ver -eq $activeVer) -and $hasOk
        if ($preserveSet.Contains($ver)) {
            Write-Output "Preserving forensic adapter dir: $ver"
        } elseif ($hasOk -and ($isActive -or $keptPromoted.Count -lt $KeepPromotedPeftCount)) {
            $keptPromoted.Add($ver)
            Remove-FileCounted (Join-Path $vd.FullName 'Modelfile')
            Write-Output "Keeping promoted PEFT adapter: $ver"
        } elseif ($hasOk) {
            Write-Output "Pruning old promoted adapter dir: $ver"
            Remove-DirCounted $vd.FullName
        } elseif ($PruneUnpromoted) {
            Write-Output "Pruning unpromoted adapter dir: $ver"
            Remove-DirCounted $vd.FullName
        } else {
            Write-Output "Leaving unpromoted adapter dir untouched (use -PruneUnpromoted or -PreserveVersions): $ver"
        }
    }
    $rejRoot = Join-Path $adaptersDir '_rejected'
    if (Test-Path -LiteralPath $rejRoot) {
        $rejDirs = Get-ChildItem -LiteralPath $rejRoot -Directory -ErrorAction SilentlyContinue | Sort-Object LastWriteTimeUtc -Descending
        for ($ri = [math]::Max(0, $KeepRejectedCount); $ri -lt $rejDirs.Count; $ri++) {
            Write-Output "Pruning old quarantined adapter: $($rejDirs[$ri].Name)"
            Remove-DirCounted $rejDirs[$ri].FullName
        }
    }
}

# 3. Clean round_tmp and leftover stage temp files (+ downloaded HF caches & scratch train datasets when requested)
Remove-DirCounted 'A:\qwen4-lora\state\round_tmp'
New-Item -ItemType Directory -Path 'A:\qwen4-lora\state\round_tmp' -Force | Out-Null
if ($CleanDownloadedData) {
    $hfHome = if ($cfg.hf_home) { [string]$cfg.hf_home } else { 'A:\qwen4-lora\hf-cache' }
    foreach ($sub in @('datasets', 'hub', 'xet')) {
        $sp = Join-Path $hfHome $sub
        if (Test-Path -LiteralPath $sp) {
            Write-Output "Deleting downloaded HF cache: $sp"
            Remove-DirCounted $sp
        }
    }
    foreach ($df in @('A:\qwen4-lora\datasets\train.jsonl', 'A:\qwen4-lora\datasets\holdout.jsonl')) {
        if (Test-Path -LiteralPath $df) {
            Write-Output "Deleting saved training dataset: $df"
            Remove-FileCounted $df
        }
    }
}

# 4. Remove non-live qwen4 Ollama tags only if native Ollama API (not llama-router) is reachable
$removedTags = @()
$afterTags = @()
$ollamaUp = $false
$baseUrl = $OllamaUrl.TrimEnd('/')
try {
    $verObj = Invoke-RestMethod -Uri "$baseUrl/api/version" -TimeoutSec 2 -ErrorAction Stop
    $verStr = [string]$verObj.version
    if ($verStr -and ($verStr -notmatch 'llama-router')) {
        [void](Invoke-RestMethod -Uri "$baseUrl/api/tags" -TimeoutSec 2 -ErrorAction Stop)
        $ollamaUp = $true
    } elseif ($verStr -match 'llama-router') {
        Write-Output "Skipping ollama rm: $baseUrl is llama-router ($verStr), not native Ollama."
    }
} catch {}
if ($ollamaUp) {
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    $prevHost = $env:OLLAMA_HOST
    $env:OLLAMA_HOST = ($baseUrl -replace '^https?://', '')
    try {
        $ollamaList = (& ollama list 2>$null) -split "`r?`n" | Select-Object -Skip 1
        foreach ($line in $ollamaList) {
            if ($line -match '^(qwen4-35b-a3b:\S+)' -and $Matches[1] -ne $liveTag) {
                Write-Output "Removing non-live Ollama tag: $($Matches[1])"
                & ollama rm $Matches[1] 2>$null | Out-Null
                if ($LASTEXITCODE -eq 0) { $removedTags += $Matches[1] }
            }
        }
        foreach ($line in ((& ollama list 2>$null) -split "`r?`n" | Select-Object -Skip 1)) {
            if ($line -match '^(qwen4-35b-a3b:\S+)') { $afterTags += $Matches[1] }
        }
    } finally { $env:OLLAMA_HOST = $prevHost; $ErrorActionPreference = $prevEap }
} else { $afterTags += $liveTag }
$fitOk = (Test-Path -LiteralPath $fitShard1) -and ((Get-Item -LiteralPath $fitShard1).Length -gt 10GB) -and (Test-Path -LiteralPath $fitShard2)

$freedGb = [math]::Round($freedBytes / 1GB, 2)
Write-Output ("CLEANUP_RESULT freed_gb={0} removed_tags={1} remaining_qwen4_tags={2} qwen4_fit_ok={3}" -f $freedGb, ($removedTags -join ','), ($afterTags -join ','), $fitOk)
