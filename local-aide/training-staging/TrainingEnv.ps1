# Shared environment, Python .venv discovery, and continuous-mode disarm helpers
# dot-sourced by run-training.ps1. Kept as a top-level .ps1 so LanStatsServer and
# AutoUpdateService automatically sync it alongside run-training.ps1.

function Resolve-SafeTrainingPath {
    param(
        [string]$CandidatePath,
        [string]$FallbackPath,
        [switch]$RequireFile
    )
    if ([string]::IsNullOrWhiteSpace($CandidatePath)) { return $FallbackPath }
    $trimmed = [Environment]::ExpandEnvironmentVariables($CandidatePath.Trim())
    try {
        if ($trimmed -match 'WindowsApps') { return $FallbackPath }
        $root = [System.IO.Path]::GetPathRoot($trimmed)
        if (-not [string]::IsNullOrWhiteSpace($root) -and -not [System.IO.Directory]::Exists($root)) {
            return $FallbackPath
        }
        if ($RequireFile -and -not (Test-Path -LiteralPath $trimmed -PathType Leaf)) {
            return $FallbackPath
        }
        return $trimmed
    } catch {
        return $FallbackPath
    }
}

function Test-PythonHasTorch {
    param([string]$PyPath)
    if ([string]::IsNullOrWhiteSpace($PyPath) -or ($PyPath -match 'WindowsApps') -or -not (Test-Path -LiteralPath $PyPath -PathType Leaf)) {
        return $false
    }
    try {
        $scriptsDir = Split-Path -Parent $PyPath
        $venvRoot = Split-Path -Parent $scriptsDir
        return (Test-Path -LiteralPath (Join-Path $venvRoot "Lib\site-packages\torch\__init__.py") -PathType Leaf) -or
               (Test-Path -LiteralPath (Join-Path $scriptsDir "Lib\site-packages\torch\__init__.py") -PathType Leaf)
    } catch {
        return $false
    }
}

function Resolve-TrainingPythonExe {
    param(
        [string]$ConfiguredPath,
        [string]$BaseTrainingDir
    )
    $candidates = New-Object 'System.Collections.Generic.List[string]'
    $addCand = {
        param([string]$p)
        if ([string]::IsNullOrWhiteSpace($p)) { return }
        $exp = [Environment]::ExpandEnvironmentVariables($p.Trim())
        if ($exp -match 'WindowsApps') { return }
        if (-not $candidates.Contains($exp)) { [void]$candidates.Add($exp) }
    }

    if ($env:OFLO_TRAIN_PYTHON) { & $addCand $env:OFLO_TRAIN_PYTHON }
    if ($env:OFLO_TRAINING_PYTHON) { & $addCand $env:OFLO_TRAINING_PYTHON }
    if ($ConfiguredPath) { & $addCand $ConfiguredPath }
    if ($BaseTrainingDir) { & $addCand (Join-Path $BaseTrainingDir ".venv\Scripts\python.exe") }
    if ($PSScriptRoot) {
        & $addCand (Join-Path $PSScriptRoot ".venv\Scripts\python.exe")
        $cur = $PSScriptRoot
        for ($i = 0; $i -lt 5 -and $cur; $i++) {
            & $addCand (Join-Path $cur "local-aide\training-staging\.venv\Scripts\python.exe")
            & $addCand (Join-Path $cur "training-cluster\.venv\Scripts\python.exe")
            $cur = Split-Path -Parent $cur
        }
    }
    if ($env:USERPROFILE) {
        & $addCand (Join-Path $env:USERPROFILE "oflo\training\.venv\Scripts\python.exe")
        & $addCand (Join-Path $env:USERPROFILE "local-aide\training-staging\.venv\Scripts\python.exe")
        & $addCand (Join-Path $env:USERPROFILE "local-aide\training\.venv\Scripts\python.exe")
        & $addCand (Join-Path $env:USERPROFILE "Offload\local-aide\training-staging\.venv\Scripts\python.exe")
        & $addCand (Join-Path $env:USERPROFILE "Offload\training-cluster\.venv\Scripts\python.exe")
    }
    & $addCand "C:\OfloClusterWorker\.venv\Scripts\python.exe"
    & $addCand "C:\OfloClusterWorker\training\.venv\Scripts\python.exe"

    foreach ($c in $candidates) {
        if ((Test-Path -LiteralPath $c -PathType Leaf) -and (Test-PythonHasTorch $c)) { return $c }
    }
    foreach ($c in $candidates) {
        if (Test-Path -LiteralPath $c -PathType Leaf) { return $c }
    }
    return (Join-Path $BaseTrainingDir ".venv\Scripts\python.exe")
}

function Find-SetupVenvScript {
    param([string]$BaseTrainingDir)
    $search = @(
        (Join-Path $BaseTrainingDir "setup-venv.ps1"),
        (Join-Path $BaseTrainingDir "scripts\setup-venv.ps1")
    )
    if ($PSScriptRoot) {
        $search += (Join-Path $PSScriptRoot "setup-venv.ps1")
        $cur = $PSScriptRoot
        for ($i = 0; $i -lt 5 -and $cur; $i++) {
            $search += (Join-Path $cur "local-aide\training-staging\setup-venv.ps1")
            $cur = Split-Path -Parent $cur
        }
    }
    if ($env:USERPROFILE) {
        $search += (Join-Path $env:USERPROFILE "local-aide\training-staging\setup-venv.ps1")
        $search += (Join-Path $env:USERPROFILE "Offload\local-aide\training-staging\setup-venv.ps1")
    }
    foreach ($s in $search) {
        if ($s -and (Test-Path -LiteralPath $s -PathType Leaf)) { return $s }
    }
    return $null
}

function Disable-PersistedContinuousOnFailure {
    param([string]$Reason)
    try {
        if ($PauseForQueryFile -and (Test-Path -LiteralPath $PauseForQueryFile)) {
            Remove-Item -LiteralPath $PauseForQueryFile -Force -ErrorAction SilentlyContinue
        }
        if ($ContinuousModeFile -and (Test-Path -LiteralPath $ContinuousModeFile)) {
            $obj = [ordered]@{
                continuousEnabled = $false
                pauseReason       = $Reason
                updatedUtc        = ([DateTime]::UtcNow.ToString("o"))
            }
            $tmpC = "$ContinuousModeFile.disarm.$PID.tmp"
            [System.IO.File]::WriteAllText($tmpC, ($obj | ConvertTo-Json -Depth 3), [System.Text.UTF8Encoding]::new($false))
            Move-Item -LiteralPath $tmpC -Destination $ContinuousModeFile -Force
        }
    } catch { }
}
