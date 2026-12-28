#Requires -Version 5.1
<#
.SYNOPSIS
    Safe Server PC clean backend reset for Oflo / JStack.
.DESCRIPTION
    Performs a 4-step allowlist-only backend cleanup while strictly preserving:
      1. Ollama models directory ($OllamaModelsDir -> $env:OLLAMA_MODELS -> $HOME\.ollama\models)
      2. LoRA adapters, checkpoints, exports, and promoted weights (<TrainingDir>\{adapters,checkpoints,exports,promoted}
         plus legacy A:\qwen4-lora\{adapters,checkpoints} if present)
      3. Persistent telemetry/history state files (telemetry.jsonl, training-inbox.jsonl, loss-history*.json, pricing-overrides.json)

    Exit codes:
      0 = Success (or -WhatIf dry-run passed all guards)
      2 = Pre-flight preservation guard ABORT (deletion candidate overlaps a protected path or weight file)
      3 = Post-flight verification receipt mismatch
#>
[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [switch]$Force,
    [string]$OllamaModelsDir = '',
    [string]$TrainingDir = '',
    [string]$LocalAideDir = '',
    [string]$ServerModeDir = '',
    [string]$ServerModeStateDir = '',
    [switch]$SkipSystemHooks,
    [switch]$SkipLegacyLoraPaths
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

if ($Force -and -not $WhatIfPreference) {
    $ConfirmPreference = 'None'
}

# --- Native Win32 Canonical Final-Path Resolver (resolves NTFS junctions, symlinks, subst) ---
if (-not ([System.Management.Automation.PSTypeName]'OfloResetPathResolver').Type) {
    Add-Type -TypeDefinition @"
using System;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;

public static class OfloResetPathResolver {
    private const uint FILE_FLAG_BACKUP_SEMANTICS = 0x02000000;
    private const uint FILE_SHARE_READ = 0x00000001;
    private const uint FILE_SHARE_WRITE = 0x00000002;
    private const uint FILE_SHARE_DELETE = 0x00000004;
    private const uint OPEN_EXISTING = 3;
    private const uint VOLUME_NAME_DOS = 0x0;

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern IntPtr CreateFileW(
        string lpFileName,
        uint dwDesiredAccess,
        uint dwShareMode,
        IntPtr lpSecurityAttributes,
        uint dwCreationDisposition,
        uint dwFlagsAndAttributes,
        IntPtr hTemplateFile
    );

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern uint GetFinalPathNameByHandleW(
        IntPtr hFile,
        StringBuilder lpszFilePath,
        uint cchFilePath,
        uint dwFlags
    );

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool CloseHandle(IntPtr hObject);

    public static string TryGetFinalPath(string path) {
        if (string.IsNullOrWhiteSpace(path)) return path;
        IntPtr handle = CreateFileW(
            path,
            0,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            IntPtr.Zero,
            OPEN_EXISTING,
            FILE_FLAG_BACKUP_SEMANTICS,
            IntPtr.Zero
        );
        if (handle == IntPtr.Zero || handle == new IntPtr(-1)) {
            return null;
        }
        try {
            var sb = new StringBuilder(1024);
            uint res = GetFinalPathNameByHandleW(handle, sb, (uint)sb.Capacity, VOLUME_NAME_DOS);
            if (res == 0) return null;
            if (res >= sb.Capacity) {
                sb = new StringBuilder((int)res + 16);
                res = GetFinalPathNameByHandleW(handle, sb, (uint)sb.Capacity, VOLUME_NAME_DOS);
                if (res == 0) return null;
            }
            string raw = sb.ToString();
            if (raw.StartsWith("\\\\?\\UNC\\", StringComparison.OrdinalIgnoreCase)) {
                raw = "\\\\" + raw.Substring(8);
            } else if (raw.StartsWith("\\\\?\\", StringComparison.OrdinalIgnoreCase)) {
                raw = raw.Substring(4);
            }
            return raw;
        } finally {
            CloseHandle(handle);
        }
    }
}
"@ -Language CSharp
}

function Normalize-PathString {
    param([string]$PathValue)
    if ([string]::IsNullOrWhiteSpace($PathValue)) { return '' }
    $p = $PathValue.Trim().Replace('/', '\')
    try {
        $p = [System.IO.Path]::GetFullPath($p)
    } catch {}
    if ($p.Length -gt 3) {
        $p = $p.TrimEnd('\')
    }
    return $p
}

function Resolve-CanonicalPath {
    param([Parameter(Mandatory = $true)][string]$InputPath)
    $norm = Normalize-PathString -PathValue $InputPath
    if ([string]::IsNullOrWhiteSpace($norm)) { return '' }

    # Walk upward until we hit an existing ancestor so junctions anywhere along the path are resolved
    $probe = $norm
    $suffixParts = New-Object 'System.Collections.Generic.List[string]'
    while (-not [string]::IsNullOrWhiteSpace($probe) -and -not (Test-Path -LiteralPath $probe)) {
        $leaf = [System.IO.Path]::GetFileName($probe)
        $parent = [System.IO.Path]::GetDirectoryName($probe)
        if ([string]::IsNullOrWhiteSpace($parent) -or $parent -ieq $probe) {
            break
        }
        if (-not [string]::IsNullOrWhiteSpace($leaf)) {
            $suffixParts.Add($leaf)
        }
        $probe = $parent
    }

    $resolvedBase = $probe
    if (-not [string]::IsNullOrWhiteSpace($probe) -and (Test-Path -LiteralPath $probe)) {
        $final = $null
        try {
            $final = [OfloResetPathResolver]::TryGetFinalPath($probe)
        } catch {
            $final = $null
        }
        if (-not [string]::IsNullOrWhiteSpace($final)) {
            $resolvedBase = Normalize-PathString -PathValue $final
        } else {
            try {
                $item = Get-Item -LiteralPath $probe -Force -ErrorAction SilentlyContinue
                if ($null -ne $item -and $item.PSObject.Properties['Target'] -and $item.Target) {
                    $tgt = @($item.Target)[0]
                    if (-not [string]::IsNullOrWhiteSpace([string]$tgt)) {
                        $resolvedBase = Normalize-PathString -PathValue ([string]$tgt)
                    }
                }
            } catch {}
        }
    }

    $result = $resolvedBase
    for ($i = $suffixParts.Count - 1; $i -ge 0; $i--) {
        $result = Join-Path $result $suffixParts[$i]
    }
    return (Normalize-PathString -PathValue $result)
}

function Test-PathOverlap {
    param(
        [Parameter(Mandatory = $true)][string]$CandidateCanonical,
        [Parameter(Mandatory = $true)][string]$ProtectedCanonical
    )
    if ([string]::IsNullOrWhiteSpace($CandidateCanonical) -or [string]::IsNullOrWhiteSpace($ProtectedCanonical)) {
        return $false
    }
    $c = Normalize-PathString -PathValue $CandidateCanonical
    $p = Normalize-PathString -PathValue $ProtectedCanonical
    if ($c -ieq $p) { return $true }
    $cPrefix = if ($c.EndsWith('\')) { $c } else { "$c\" }
    $pPrefix = if ($p.EndsWith('\')) { $p } else { "$p\" }
    # Candidate contains protected OR candidate is inside protected
    if ($p.StartsWith($cPrefix, [System.StringComparison]::OrdinalIgnoreCase)) { return $true }
    if ($c.StartsWith($pPrefix, [System.StringComparison]::OrdinalIgnoreCase)) { return $true }
    return $false
}

function Measure-ProtectedSet {
    param([string[]]$Paths)
    $uniqueRoots = New-Object 'System.Collections.Generic.List[string]'
    $seen = New-Object 'System.Collections.Generic.HashSet[string]' ([System.StringComparer]::OrdinalIgnoreCase)
    foreach ($rawPath in @($Paths)) {
        if ([string]::IsNullOrWhiteSpace($rawPath)) { continue }
        $canon = Resolve-CanonicalPath -InputPath $rawPath
        if (-not [string]::IsNullOrWhiteSpace($canon) -and $seen.Add($canon)) {
            $uniqueRoots.Add($canon)
        }
    }

    # Drop nested roots already covered by another root in the same set so files are never double-counted
    $topRoots = New-Object 'System.Collections.Generic.List[string]'
    foreach ($r in $uniqueRoots) {
        $covered = $false
        foreach ($other in $uniqueRoots) {
            if ($other -ieq $r) { continue }
            $otherPrefix = if ($other.EndsWith('\')) { $other } else { "$other\" }
            if ($r.StartsWith($otherPrefix, [System.StringComparison]::OrdinalIgnoreCase)) {
                $covered = $true
                break
            }
        }
        if (-not $covered) { $topRoots.Add($r) }
    }

    [long]$fileCount = 0
    [long]$totalBytes = 0
    $existingRoots = New-Object 'System.Collections.Generic.List[string]'
    foreach ($root in $topRoots) {
        if (Test-Path -LiteralPath $root) {
            $existingRoots.Add($root)
            $item = Get-Item -LiteralPath $root -Force -ErrorAction SilentlyContinue
            if ($null -ne $item -and -not $item.PSIsContainer) {
                $fileCount += 1
                $totalBytes += [long]$item.Length
            } else {
                $files = @(Get-ChildItem -LiteralPath $root -Recurse -File -Force -ErrorAction SilentlyContinue)
                foreach ($f in $files) {
                    $fileCount += 1
                    $totalBytes += [long]$f.Length
                }
            }
        }
    }

    return [ordered]@{
        CanonicalRoots = @($topRoots.ToArray())
        ExistingRoots  = @($existingRoots.ToArray())
        FileCount      = $fileCount
        TotalBytes     = $totalBytes
    }
}

function Test-NeverTouchFileName {
    param([string]$PathValue)
    if ([string]::IsNullOrWhiteSpace($PathValue)) { return $false }
    $leaf = [System.IO.Path]::GetFileName($PathValue)
    if ([string]::IsNullOrWhiteSpace($leaf)) { return $false }
    if ($leaf -ieq 'telemetry.jsonl') { return $true }
    if ($leaf -ieq 'training-inbox.jsonl') { return $true }
    if ($leaf -ieq 'pricing-overrides.json') { return $true }
    if ($leaf -like 'loss-history*.json') { return $true }
    if ($leaf -like '*.gguf' -or $leaf -like '*.safetensors') { return $true }
    return $false
}

# ==============================================================================
# STEP 1: PRE-FLIGHT PRESERVATION GUARD
# ==============================================================================
Write-Host '=== Step 1: Pre-Flight Preservation Guard ===' -ForegroundColor Cyan

$resolvedHome = if ($HOME) { $HOME } else { $env:USERPROFILE }
$resolvedLocalAide = if (-not [string]::IsNullOrWhiteSpace($LocalAideDir)) {
    Normalize-PathString -PathValue $LocalAideDir
} else {
    Normalize-PathString -PathValue (Join-Path $resolvedHome 'local-aide')
}

$resolvedOllamaDir = if (-not [string]::IsNullOrWhiteSpace($OllamaModelsDir)) {
    $OllamaModelsDir
} elseif (-not [string]::IsNullOrWhiteSpace($env:OLLAMA_MODELS)) {
    $env:OLLAMA_MODELS
} else {
    Join-Path $resolvedHome '.ollama\models'
}
$canonOllamaDir = Resolve-CanonicalPath -InputPath $resolvedOllamaDir

$resolvedTrainingDir = if (-not [string]::IsNullOrWhiteSpace($TrainingDir)) {
    $TrainingDir
} elseif (-not [string]::IsNullOrWhiteSpace($env:OFLO_TRAINING_DIR)) {
    $env:OFLO_TRAINING_DIR
} elseif (-not [string]::IsNullOrWhiteSpace($env:LOCAL_AIDE_TRAINING_DIR)) {
    $env:LOCAL_AIDE_TRAINING_DIR
} else {
    Join-Path $resolvedHome 'oflo\training'
}

$ollamaProtectedList = New-Object 'System.Collections.Generic.List[string]'
$ollamaProtectedList.Add($canonOllamaDir)

$loraProtectedList = New-Object 'System.Collections.Generic.List[string]'
foreach ($sub in @('adapters', 'checkpoints', 'exports', 'promoted')) {
    $loraProtectedList.Add((Resolve-CanonicalPath -InputPath (Join-Path $resolvedTrainingDir $sub)))
}
if (-not $SkipLegacyLoraPaths) {
    foreach ($legacyPath in @('A:\qwen4-lora\adapters', 'A:\qwen4-lora\checkpoints')) {
        if (Test-Path -LiteralPath $legacyPath) {
            $loraProtectedList.Add((Resolve-CanonicalPath -InputPath $legacyPath))
        }
    }
}

$preOllama = Measure-ProtectedSet -Paths ($ollamaProtectedList.ToArray())
$preLora = Measure-ProtectedSet -Paths ($loraProtectedList.ToArray())

$allProtectedCanonical = New-Object 'System.Collections.Generic.List[string]'
foreach ($p in @($preOllama['CanonicalRoots'])) { $allProtectedCanonical.Add($p) }
foreach ($p in @($preLora['CanonicalRoots'])) { $allProtectedCanonical.Add($p) }

Write-Host ("  Protected Ollama Models : {0} ({1} files, {2} bytes)" -f ($preOllama['CanonicalRoots'] -join '; '), $preOllama['FileCount'], $preOllama['TotalBytes']) -ForegroundColor Green
Write-Host ("  Protected LoRA Weights  : {0} ({1} files, {2} bytes)" -f ($preLora['CanonicalRoots'] -join '; '), $preLora['FileCount'], $preLora['TotalBytes']) -ForegroundColor Green

# Build strict allowlist of backend cleanup candidates
$stateDir = Join-Path $resolvedLocalAide 'state'
$engineDir = Join-Path $resolvedLocalAide 'engine'
$activeShardsPath = Normalize-PathString -PathValue (Join-Path $engineDir 'active-shards')
$activeShardsPrevPath = Normalize-PathString -PathValue (Join-Path $engineDir 'active-shards.prev')

$deletionCandidates = New-Object 'System.Collections.Generic.List[string]'
$staticCandidates = @(
    (Join-Path $resolvedLocalAide 'config.json'),
    (Join-Path $resolvedLocalAide 'swarm-config.json'),
    (Join-Path $engineDir 'engine-config.json'),
    (Join-Path $engineDir 'engine-config.json.bak'),
    $activeShardsPath,
    $activeShardsPrevPath,
    (Join-Path $engineDir 'active-shards.manifest.json'),
    (Join-Path $engineDir 'active-shards.manifest.json.bak'),
    (Join-Path $resolvedLocalAide 'monitor'),
    (Join-Path $stateDir 'oflo-config.json'),
    (Join-Path $stateDir 'oflo-config.json.bak'),
    (Join-Path $stateDir 'oflo-secrets.bin'),
    (Join-Path $stateDir 'paired-clients.json'),
    (Join-Path $stateDir 'resolved-endpoint.json'),
    (Join-Path $stateDir 'gateway-token.txt'),
    (Join-Path $stateDir 'active-model.json'),
    (Join-Path $stateDir 'monitor-settings.json'),
    (Join-Path $stateDir 'monitor-prefs.json'),
    (Join-Path $stateDir 'slots'),
    (Join-Path $stateDir 'agents'),
    (Join-Path $stateDir 'cache'),
    (Join-Path $stateDir 'outputs')
)
foreach ($sc in $staticCandidates) {
    $deletionCandidates.Add((Normalize-PathString -PathValue $sc))
}
if (Test-Path -LiteralPath $engineDir) {
    foreach ($pat in @('engine-config.json.corrupt-*', 'active-shards.manifest.json.corrupt-*')) {
        $corruptMatches = @(Get-ChildItem -LiteralPath $engineDir -Filter $pat -File -Force -ErrorAction SilentlyContinue)
        foreach ($cm in $corruptMatches) {
            $deletionCandidates.Add((Normalize-PathString -PathValue $cm.FullName))
        }
    }
}
if (Test-Path -LiteralPath $stateDir) {
    foreach ($pat in @('circuit-breaker*.json', 'oflo-config.json.corrupt-*')) {
        $cbMatches = @(Get-ChildItem -LiteralPath $stateDir -Filter $pat -File -Force -ErrorAction SilentlyContinue)
        foreach ($cb in $cbMatches) {
            $deletionCandidates.Add((Normalize-PathString -PathValue $cb.FullName))
        }
    }
}

function Write-AbortAndExit {
    param(
        [Parameter(Mandatory = $true)][string]$Message,
        [Parameter(Mandatory = $true)][int]$ExitCode
    )
    try { [Console]::Error.WriteLine($Message) } catch {}
    Write-Host $Message -ForegroundColor Red
    exit $ExitCode
}

# Assert NO deletion candidate overlaps ANY protected path (including via junctions/symlinks or nested reparse points!)
foreach ($cand in $deletionCandidates) {
    if (Test-NeverTouchFileName -PathValue $cand) {
        Write-AbortAndExit -Message "ABORT [EXIT 2]: Deletion candidate '$cand' matches a never-touch protected file pattern!" -ExitCode 2
    }

    $candCanon = Resolve-CanonicalPath -InputPath $cand
    foreach ($prot in $allProtectedCanonical) {
        if (Test-PathOverlap -CandidateCanonical $candCanon -ProtectedCanonical $prot) {
            Write-AbortAndExit -Message "ABORT [EXIT 2]: Deletion candidate '$cand' (canonical: '$candCanon') overlaps protected path '$prot'!" -ExitCode 2
        }
    }

    # If candidate is an existing directory, also inspect every descendant reparse point & protected weight file
    if (Test-Path -LiteralPath $cand) {
        $candItem = Get-Item -LiteralPath $cand -Force -ErrorAction SilentlyContinue
        if ($null -ne $candItem -and $candItem.PSIsContainer) {
            $isActiveShards = ($cand -ieq $activeShardsPath) -or ($cand -ieq $activeShardsPrevPath)
            # Check descendant reparse points (junctions/symlinks nested inside candidate dir)
            $descendants = @(Get-ChildItem -LiteralPath $cand -Recurse -Force -ErrorAction SilentlyContinue)
            foreach ($desc in $descendants) {
                if (($desc.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
                    $descCanon = Resolve-CanonicalPath -InputPath $desc.FullName
                    foreach ($prot in $allProtectedCanonical) {
                        if (Test-PathOverlap -CandidateCanonical $descCanon -ProtectedCanonical $prot) {
                            Write-AbortAndExit -Message "ABORT [EXIT 2]: Reparse point '$($desc.FullName)' (canonical: '$descCanon') inside '$cand' overlaps protected path '$prot'!" -ExitCode 2
                        }
                    }
                }
                if (-not $desc.PSIsContainer) {
                    $ext = $desc.Extension.ToLowerInvariant()
                    if ($ext -eq '.safetensors') {
                        Write-AbortAndExit -Message "ABORT [EXIT 2]: Found protected .safetensors weight file '$($desc.FullName)' inside deletion candidate '$cand'!" -ExitCode 2
                    }
                    if (-not $isActiveShards -and $ext -eq '.gguf') {
                        Write-AbortAndExit -Message "ABORT [EXIT 2]: Found protected .gguf model file '$($desc.FullName)' inside deletion candidate '$cand'!" -ExitCode 2
                    }
                    if (-not $isActiveShards -and (Test-NeverTouchFileName -PathValue $desc.FullName)) {
                        Write-AbortAndExit -Message "ABORT [EXIT 2]: Found protected state file '$($desc.FullName)' inside deletion candidate '$cand'!" -ExitCode 2
                    }
                }
            }
        }
    }
}
Write-Host "  Pre-flight overlap guard PASSED ($($deletionCandidates.Count) allowlisted candidates verified disjoint)." -ForegroundColor Green

# ==============================================================================
# STEP 2: RESTORE DESKTOP FIRST IF SERVER MODE ACTIVE
# ==============================================================================
Write-Host '=== Step 2: Check & Restore Active Server Mode ===' -ForegroundColor Cyan

$repoRoot = Split-Path -Parent $PSScriptRoot
$smStateCandidates = New-Object 'System.Collections.Generic.List[string]'
if (-not [string]::IsNullOrWhiteSpace($ServerModeStateDir)) {
    $smStateCandidates.Add((Join-Path $ServerModeStateDir 'server-mode-state.json'))
}
if (-not $SkipSystemHooks) {
    $smStateCandidates.Add('C:\ProgramData\LocalAideServerMode\state\server-mode-state.json')
    $smStateCandidates.Add((Join-Path $resolvedHome 'local-aide-server\state\server-mode-state.json'))
}
if (-not [string]::IsNullOrWhiteSpace($ServerModeDir)) {
    $smStateCandidates.Add((Join-Path $ServerModeDir 'state\server-mode-state.json'))
}

$activeSmStatePath = $null
$activeSmPhase = ''
foreach ($smPath in $smStateCandidates) {
    if (-not [string]::IsNullOrWhiteSpace($smPath) -and (Test-Path -LiteralPath $smPath)) {
        try {
            $smObj = Get-Content -LiteralPath $smPath -Raw -Encoding UTF8 | ConvertFrom-Json
            $isEnabled = ($null -ne $smObj -and $smObj.PSObject.Properties['enabled'] -and [bool]$smObj.enabled)
            $phase = if ($null -ne $smObj -and $smObj.PSObject.Properties['phase']) { [string]$smObj.phase } else { '' }
            $activePhases = @('ServerModeSafe', 'ServerModeDedicatedAI_Active', 'ServerModeDedicatedAI_RebootPending', 'Applying', 'Degraded')
            if ($isEnabled -or ($activePhases -contains $phase)) {
                $activeSmStatePath = $smPath
                $activeSmPhase = $phase
                break
            }
        } catch {}
    }
}

$serverModeRestored = $false
if ($activeSmStatePath) {
    $foundSmStateDir = Split-Path -Parent $activeSmStatePath
    $smScriptCandidates = @()
    if (-not [string]::IsNullOrWhiteSpace($ServerModeDir)) { $smScriptCandidates += (Join-Path $ServerModeDir 'server-mode.ps1') }
    $smScriptCandidates += 'C:\ProgramData\LocalAideServerMode\bin\server-mode.ps1'
    $smScriptCandidates += (Join-Path $resolvedHome 'local-aide-server\server-mode.ps1')
    $smScriptCandidates += (Join-Path $repoRoot 'server-mode\server-mode.ps1')

    $smScript = $null
    foreach ($candScript in $smScriptCandidates) {
        if ($candScript -and (Test-Path -LiteralPath $candScript)) {
            $smScript = $candScript
            break
        }
    }

    if ($smScript) {
        if ($PSCmdlet.ShouldProcess("$smScript (StateDir=$foundSmStateDir, Phase=$activeSmPhase)", 'Restore Desktop from Server Mode')) {
            Write-Host "  Server Mode active ($activeSmPhase). Restoring Desktop before removing tasks..." -ForegroundColor Yellow
            $global:LASTEXITCODE = 0
            & $smScript -Action Restore -Scope All -StateDir $foundSmStateDir
            if ($null -eq $LASTEXITCODE -or $LASTEXITCODE -eq 0) {
                $serverModeRestored = $true
            } else {
                Write-Warning "Server Mode restore exited with code $LASTEXITCODE; continuing cleanup."
            }
        }
    } else {
        Write-Warning "Server Mode state at '$activeSmStatePath' is active ($activeSmPhase), but server-mode.ps1 was not found."
    }
} else {
    Write-Host '  Server Mode is not active (Desktop already normal).' -ForegroundColor DarkGray
}

# ==============================================================================
# STEP 3: ALLOWLIST-ONLY BACKEND CLEANUP
# ==============================================================================
Write-Host '=== Step 3: Allowlist-Only Backend Cleanup ===' -ForegroundColor Cyan

$stoppedProcesses = 0
$unregisteredTasks = 0
$removedRunKeys = 0
$removedPaths = 0

if (-not $SkipSystemHooks) {
    # Pre-import read-only query modules with -WhatIf:$false so -WhatIf never emits noisy Set-Alias lines
    try { Import-Module CimCmdlets -WhatIf:$false -ErrorAction SilentlyContinue } catch {}
    try { Import-Module ScheduledTasks -WhatIf:$false -ErrorAction SilentlyContinue } catch {}

    # 3a. Stop allowlisted backend processes (NEVER stopping ollama!)
    $directStopNames = @('Oflo', 'LocalAideMonitor', 'jstack-router', 'oflo-mcp')
    foreach ($procName in $directStopNames) {
        $procs = @(Get-Process -Name $procName -ErrorAction SilentlyContinue)
        foreach ($pr in $procs) {
            if ($pr.Id -eq $PID) { continue }
            if ($PSCmdlet.ShouldProcess("$($pr.ProcessName) (PID $($pr.Id))", 'Stop process')) {
                try {
                    Stop-Process -Id $pr.Id -Force -ErrorAction Stop
                    $stoppedProcesses++
                    Write-Host "  Stopped process: $($pr.ProcessName) (PID $($pr.Id))" -ForegroundColor Yellow
                } catch {
                    Write-Warning "Could not stop $($pr.ProcessName) (PID $($pr.Id)): $_"
                }
            }
        }
    }

    $wmiProcs = @(Get-CimInstance -ClassName Win32_Process -ErrorAction SilentlyContinue)
    foreach ($wp in $wmiProcs) {
        $wpId = [int]$wp.ProcessId
        if ($wpId -le 4 -or $wpId -eq $PID) { continue }
        $wpName = ([string]$wp.Name).ToLowerInvariant()
        $wpExe = [string]$wp.ExecutablePath
        $wpCmd = [string]$wp.CommandLine
        $shouldStop = $false
        $reason = ''

        if ($wpName -eq 'llama-server.exe') {
            if (($wpExe -match 'local-aide[\\/]engine') -or ($wpCmd -match 'local-aide[\\/]engine')) {
                $shouldStop = $true
                $reason = 'llama-server in local-aide\engine'
            }
        } elseif ($wpName -eq 'node.exe') {
            if ($wpCmd -match '(llama-router\.mjs|local-aide-mcp\.mjs)') {
                $shouldStop = $true
                $reason = 'node running llama-router.mjs/local-aide-mcp.mjs'
            }
        } elseif ($wpName -in @('python.exe', 'pythonw.exe')) {
            if ($wpCmd -match 'continuous_trainer\.py') {
                $shouldStop = $true
                $reason = 'python running continuous_trainer.py'
            }
        }

        if ($shouldStop) {
            if ($PSCmdlet.ShouldProcess("$($wp.Name) (PID $wpId, $reason)", 'Stop process')) {
                try {
                    Stop-Process -Id $wpId -Force -ErrorAction Stop
                    $stoppedProcesses++
                    Write-Host "  Stopped process: $($wp.Name) (PID $wpId — $reason)" -ForegroundColor Yellow
                } catch {
                    Write-Warning "Could not stop $($wp.Name) (PID $wpId): $_"
                }
            }
        }
    }

    # 3b. Unregister scheduled tasks strictly matching \LocalAide*, \Oflo*, \JStack*
    $allTasks = @(Get-ScheduledTask -ErrorAction SilentlyContinue)
    foreach ($task in $allTasks) {
        $fullTaskPath = "$($task.TaskPath)$($task.TaskName)"
        if ($fullTaskPath -match '^\\(LocalAide|Oflo|JStack)') {
            if ($PSCmdlet.ShouldProcess($fullTaskPath, 'Unregister scheduled task')) {
                try {
                    Unregister-ScheduledTask -TaskPath $task.TaskPath -TaskName $task.TaskName -Confirm:$false -ErrorAction Stop
                    $unregisteredTasks++
                    Write-Host "  Unregistered task: $fullTaskPath" -ForegroundColor Yellow
                } catch {
                    Write-Warning "Could not unregister scheduled task ${fullTaskPath}: $_"
                }
            }
        }
    }

    # 3c. Remove HKCU Run entries for LocalAideMonitor / Oflo
    $hkcuRun = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Run'
    if (Test-Path -LiteralPath $hkcuRun) {
        $runProps = Get-ItemProperty -LiteralPath $hkcuRun -ErrorAction SilentlyContinue
        foreach ($entryName in @('LocalAideMonitor', 'Oflo')) {
            if ($null -ne $runProps -and $runProps.PSObject.Properties.Name -contains $entryName) {
                if ($PSCmdlet.ShouldProcess("$hkcuRun\$entryName", 'Remove HKCU Run entry')) {
                    try {
                        Remove-ItemProperty -LiteralPath $hkcuRun -Name $entryName -ErrorAction Stop
                        $removedRunKeys++
                        Write-Host "  Removed HKCU Run entry: $entryName" -ForegroundColor Yellow
                    } catch {
                        Write-Warning "Could not remove HKCU Run entry '${entryName}': $_"
                    }
                }
            }
        }
    }
} else {
    Write-Host '  [Sandbox] -SkipSystemHooks active: skipping live process, ScheduledTask, and HKCU Run hooks.' -ForegroundColor DarkGray
}

# 3d. Remove ONLY allowlisted backend config/runtime files & folders
if ($stoppedProcesses -gt 0) {
    Start-Sleep -Milliseconds 300
}
foreach ($cand in $deletionCandidates) {
    if (-not (Test-Path -LiteralPath $cand)) { continue }
    $candItem = Get-Item -LiteralPath $cand -Force -ErrorAction SilentlyContinue
    if ($null -eq $candItem) { continue }

    if ($PSCmdlet.ShouldProcess($cand, 'Remove allowlisted backend runtime path')) {
        $maxRemoveAttempts = 5
        for ($attempt = 1; $attempt -le $maxRemoveAttempts; $attempt++) {
            try {
                # For a directory junction/symlink itself (unlikely since guard checked target, still safe): unlink without traversing
                if ($candItem.PSIsContainer -and (($candItem.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0)) {
                    [System.IO.Directory]::Delete($cand, $false)
                } elseif ($candItem.PSIsContainer) {
                    Remove-Item -LiteralPath $cand -Recurse -Force -ErrorAction Stop
                } else {
                    Remove-Item -LiteralPath $cand -Force -ErrorAction Stop
                }
                break
            } catch {
                if ($attempt -eq $maxRemoveAttempts) { throw }
                Start-Sleep -Milliseconds (150 * $attempt)
            }
        }
        $removedPaths++
        Write-Host "  Removed: $cand" -ForegroundColor Yellow
    }
}

# ==============================================================================
# STEP 4: POST-FLIGHT PRESERVATION RECEIPT
# ==============================================================================
Write-Host '=== Step 4: Post-Flight Preservation Receipt ===' -ForegroundColor Cyan

$postOllama = Measure-ProtectedSet -Paths ($ollamaProtectedList.ToArray())
$postLora = Measure-ProtectedSet -Paths ($loraProtectedList.ToArray())

$ollamaIntact = ($postOllama['FileCount'] -eq $preOllama['FileCount']) -and ($postOllama['TotalBytes'] -eq $preOllama['TotalBytes'])
$loraIntact = ($postLora['FileCount'] -eq $preLora['FileCount']) -and ($postLora['TotalBytes'] -eq $preLora['TotalBytes'])

$modeLabel = if ($WhatIfPreference) { 'WHATIF (DRY RUN)' } else { 'LIVE RESET' }
Write-Host '------------------------------------------------------------' -ForegroundColor DarkCyan
Write-Host "  OFLO SERVER BACKEND RESET — PRESERVATION RECEIPT [$modeLabel]" -ForegroundColor Cyan
Write-Host '------------------------------------------------------------' -ForegroundColor DarkCyan
Write-Host ("  Server Mode Restored : {0}" -f $serverModeRestored)
Write-Host ("  Processes Stopped    : {0}" -f $stoppedProcesses)
Write-Host ("  Tasks Unregistered   : {0}" -f $unregisteredTasks)
Write-Host ("  HKCU Run Removed     : {0}" -f $removedRunKeys)
Write-Host ("  Allowlist Removed    : {0}" -f $removedPaths)
Write-Host '------------------------------------------------------------' -ForegroundColor DarkCyan
Write-Host ("  Ollama Models Pre    : {0} files / {1} bytes" -f $preOllama['FileCount'], $preOllama['TotalBytes'])
Write-Host ("  Ollama Models Post   : {0} files / {1} bytes  [{2}]" -f $postOllama['FileCount'], $postOllama['TotalBytes'], $(if ($ollamaIntact) { 'VERIFIED 100% UNCHANGED' } else { 'MISMATCH!' })) -ForegroundColor $(if ($ollamaIntact) { 'Green' } else { 'Red' })
Write-Host ("  LoRA Weights Pre     : {0} files / {1} bytes" -f $preLora['FileCount'], $preLora['TotalBytes'])
Write-Host ("  LoRA Weights Post    : {0} files / {1} bytes  [{2}]" -f $postLora['FileCount'], $postLora['TotalBytes'], $(if ($loraIntact) { 'VERIFIED 100% UNCHANGED' } else { 'MISMATCH!' })) -ForegroundColor $(if ($loraIntact) { 'Green' } else { 'Red' })
Write-Host '------------------------------------------------------------' -ForegroundColor DarkCyan

if (-not $ollamaIntact -or -not $loraIntact) {
    Write-AbortAndExit -Message 'POST-FLIGHT VERIFICATION FAILED: Protected Ollama models or LoRA adapter counts/bytes changed!' -ExitCode 3
}

exit 0
