param(
    [string]$SourceRoot = (Split-Path -Parent $PSScriptRoot),
    [string]$RemoteHost = $(if ($env:OFLO_REMOTE_HOST) { $env:OFLO_REMOTE_HOST } else { "" }),
    [string]$RemoteBase = $(
        if ($env:OFLO_TRAINING_DIR) { $env:OFLO_TRAINING_DIR }
        elseif ($env:LOCAL_AIDE_TRAINING_DIR) { $env:LOCAL_AIDE_TRAINING_DIR }
        else { Join-Path $env:USERPROFILE "oflo\training" }
    ),
    [string]$RemoteEngine = $(
        if ($env:OFLO_ENGINE_DIR) { $env:OFLO_ENGINE_DIR }
        else { Join-Path $env:USERPROFILE "local-aide\engine" }
    ),
    [switch]$SkipVerify
)
$ErrorActionPreference = "Stop"
$utf8NoBom = [System.Text.UTF8Encoding]::new($false)
$staging = Join-Path $SourceRoot "training-staging"
$stamp = (Get-Date).ToUniversalTime().ToString("yyyyMMdd-HHmmss")
$backupDir = "$RemoteBase\state\deploy-backup-$stamp"
$scriptFiles = @(
    "adapter_state.py", "probe_grader.py", "status_writer.py", "eval_metrics.py",
    "export_adapter.py", "aa_intelligence_eval.py", "eval_and_promote.py",
    "train_lora.py", "continuous_trainer.py", "fit_control.py", "dataset_stream.py",
    "training-packs.json", "training_advisor.py", "dataset_packs.py",
    "dataset_cursor.py", "prepare_dataset.py", "distill.py",
    "cluster_trainer.py", "cluster_worker_runner.py", "cluster_client.py",
    "pipeline_parallel_runner.py",
    "grpo_rewards.py", "method_runners.py"
)
$rootFiles = @("config.json", "TrainingEnv.ps1", "run-training.ps1", "cleanup-storage.ps1", "requirements-training.txt", "setup-venv.ps1")
$benchFiles = @("aa_intelligence_probes.jsonl", "aa_probe_fixtures.jsonl", "local_aide_probes.jsonl")
$engineFiles = @("switch-engine.mjs", "llama-router.mjs") # Explicitly excludes engine-config.json!

if (-not [string]::IsNullOrWhiteSpace($RemoteHost) -and $RemoteHost -notmatch '^[A-Za-z0-9._-]+$') {
    throw "RemoteHost contains invalid characters."
}
$isLocalDeploy = [string]::IsNullOrWhiteSpace($RemoteHost) -or ($RemoteHost -in @("localhost", "127.0.0.1"))

function Escape-PsSingleQuoted([string]$Value) {
    if ($null -eq $Value) { return "" }
    return ($Value -replace "'", "''")
}
$RemoteBaseEsc = Escape-PsSingleQuoted $RemoteBase
$RemoteEngineEsc = Escape-PsSingleQuoted $RemoteEngine
$backupDirEsc = Escape-PsSingleQuoted $backupDir

function Normalize-And-Hash([string]$Path) {
    $bytes = [System.IO.File]::ReadAllBytes($Path)
    if ($bytes.Length -ge 3 -and $bytes[0] -eq 0xEF -and $bytes[1] -eq 0xBB -and $bytes[2] -eq 0xBF) {
        $bytes = $bytes[3..($bytes.Length - 1)]
    }
    $norm = [System.Text.Encoding]::UTF8.GetString($bytes) -replace "`r`n", "`n"
    $tmp = [System.IO.Path]::GetTempFileName()
    [System.IO.File]::WriteAllText($tmp, $norm, $utf8NoBom)
    return $tmp
}
function Invoke-RemotePs([string]$Script) {
    if ($isLocalDeploy) {
        $sb = [scriptblock]::Create($Script)
        & $sb
        return
    }
    $enc = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($Script))
    ssh $RemoteHost powershell -NoProfile -EncodedCommand $enc
    if ($LASTEXITCODE -ne 0) { throw "Remote PowerShell failed (exit $LASTEXITCODE)" }
}
function Send-File([string]$Local, [string]$RemoteWin) {
    $tmp = Normalize-And-Hash $Local
    try {
        $rDir = [System.IO.Path]::GetDirectoryName($RemoteWin)
        if ($isLocalDeploy) {
            if ($rDir -and -not (Test-Path -LiteralPath $rDir)) {
                New-Item -ItemType Directory -Force -Path $rDir | Out-Null
            }
            Copy-Item -LiteralPath $tmp -Destination $RemoteWin -Force
        } else {
            $rDirEsc = Escape-PsSingleQuoted $rDir
            Invoke-RemotePs "New-Item -ItemType Directory -Force -Path '$rDirEsc' | Out-Null" | Out-Null
            $scpDst = "${RemoteHost}:/" + ($RemoteWin -replace "\\", "/")
            scp -q $tmp $scpDst
            if ($LASTEXITCODE -ne 0) { throw "scp failed for $Local -> $scpDst" }
        }
    } finally { Remove-Item -LiteralPath $tmp -Force -ErrorAction SilentlyContinue }
}
Invoke-RemotePs @"
New-Item -ItemType Directory -Force -Path '$backupDirEsc\scripts','$backupDirEsc\benchmarks','$backupDirEsc\engine' | Out-Null
if (Test-Path '$RemoteBaseEsc\scripts') {
  Copy-Item '$RemoteBaseEsc\scripts\*.py' '$backupDirEsc\scripts\' -Force -ErrorAction SilentlyContinue
  Copy-Item '$RemoteBaseEsc\scripts\*.json' '$backupDirEsc\scripts\' -Force -ErrorAction SilentlyContinue
}
foreach (`$rf in @('config.json','run-training.ps1','cleanup-storage.ps1')) {
  `$p = Join-Path '$RemoteBaseEsc' `$rf; if (Test-Path `$p) { Copy-Item `$p '$backupDirEsc\' -Force }
}
if (Test-Path '$RemoteBaseEsc\benchmarks') { Copy-Item '$RemoteBaseEsc\benchmarks\*.jsonl' '$backupDirEsc\benchmarks\' -Force -ErrorAction SilentlyContinue }
foreach (`$ef in @('switch-engine.mjs','llama-router.mjs')) {
  `$p = Join-Path '$RemoteEngineEsc' `$ef; if (Test-Path `$p) { Copy-Item `$p '$backupDirEsc\engine\' -Force }
}
"@ | Out-Null
foreach ($f in $scriptFiles) { $p = Join-Path $staging $f; if (Test-Path -LiteralPath $p) { Send-File $p "$RemoteBase\scripts\$f" } }
foreach ($f in $rootFiles) { $p = Join-Path $staging $f; if (Test-Path -LiteralPath $p) { Send-File $p "$RemoteBase\$f" } }
foreach ($f in $benchFiles) { $p = Join-Path $staging "benchmarks\$f"; if (Test-Path -LiteralPath $p) { Send-File $p "$RemoteBase\benchmarks\$f" } }
foreach ($f in $engineFiles) { $p = Join-Path $SourceRoot "engine\$f"; if (Test-Path -LiteralPath $p) { Send-File $p "$RemoteEngine\$f" } }
Write-Output "DEPLOY_OK target=$(if ($isLocalDeploy) { 'local' } else { $RemoteHost }) backup=$backupDir (engine-config.json excluded)"
if (-not $SkipVerify -and -not $isLocalDeploy) {
    $parityScript = Join-Path $SourceRoot "scripts\verify-training-parity.mjs"
    if (Test-Path -LiteralPath $parityScript) {
        node $parityScript --host $RemoteHost
        if ($LASTEXITCODE -ne 0) { throw "verify-training-parity.mjs failed after deploy!" }
    }
}
