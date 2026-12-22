# Restore Qwen4 Base Model & Local-Aide State
param(
    [string]$ConfigPath = 'A:\qwen4-lora\config.json'
)
$ErrorActionPreference = 'Stop'

$cfg = Get-Content -LiteralPath $ConfigPath -Raw -Encoding UTF8 | ConvertFrom-Json
$liveTag = [string]$cfg.ollama_live_tag
$shard1 = [string]$cfg.local_gguf_shard1
if (-not (Test-Path -LiteralPath $shard1)) {
    $shard1 = 'A:\qwen4-lora\base-gguf\Qwen4-35B-A3B-DMix-IQ4_XS-00001-of-00002.gguf'
}
if (-not (Test-Path -LiteralPath $shard1)) {
    throw "Base GGUF shard 1 not found in $env:USERPROFILE\qwen4-fit or A:\qwen4-lora\base-gguf"
}

$tmpModelfile = Join-Path $env:TEMP 'qwen4-restore-Modelfile'
$lines = @("FROM $($shard1 -replace '\\','/')")
if ($cfg.ollama_parameters) {
    foreach ($p in $cfg.ollama_parameters.PSObject.Properties) {
        $lines += "PARAMETER $($p.Name) $($p.Value)"
    }
}
[System.IO.File]::WriteAllText($tmpModelfile, ($lines -join "`n") + "`n", (New-Object System.Text.UTF8Encoding($false)))

Write-Output "Restoring $liveTag from $shard1 ..."
& ollama create $liveTag -f $tmpModelfile
if ($LASTEXITCODE -ne 0) { throw "ollama create failed with exit code $LASTEXITCODE" }
Remove-Item -LiteralPath $tmpModelfile -Force -ErrorAction SilentlyContinue

# Clean up any temporary qwen4 tags
$tags = (& ollama list 2>$null) -split "`r?`n" | Select-Object -Skip 1
foreach ($line in $tags) {
    if ($line -match '^(qwen4-35b-a3b:\S+)') {
        $tag = $Matches[1]
        if ($tag -ne $liveTag) {
            Write-Output "Removing extra tag $tag ..."
            & ollama rm $tag 2>$null | Out-Null
        }
    }
}

# Fetch new digest
$digest = ''
try {
    $resp = Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/tags' -TimeoutSec 10
    $m = $resp.models | Where-Object { $_.name -eq $liveTag } | Select-Object -First 1
    if ($m -and $m.digest) { $digest = [string]$m.digest }
} catch {}

$activeObj = [ordered]@{
    model       = $liveTag
    version     = 'base'
    digest      = $digest
    promotedUtc = [DateTimeOffset]::UtcNow.ToString('o')
    restored    = $true
}
$activeJson = $activeObj | ConvertTo-Json -Depth 4
foreach ($p in @('A:\qwen4-lora\state\active-model.json', (Join-Path $env:USERPROFILE 'local-aide\state\active-model.json'))) {
    $dir = Split-Path -Parent $p
    if (-not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    [System.IO.File]::WriteAllText($p, $activeJson, (New-Object System.Text.UTF8Encoding($false)))
}

# Clear local-aide prompt cache
$cacheDir = Join-Path $env:USERPROFILE 'local-aide\state\cache'
if (Test-Path -LiteralPath $cacheDir) {
    Get-ChildItem -LiteralPath $cacheDir -File -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue
}
Write-Output "Restored $liveTag (digest=$digest) and cleared local-aide cache."
