[CmdletBinding()]
param(
    [switch]$Force,
    [int]$MaxSteps = 0,
    [switch]$DryRun,
    [switch]$Continuous,
    [int]$MaxRounds = 0,
    [switch]$StageOnExit,
    [string]$WindowStart = "",
    [string]$WindowEnd = "",
    [string]$BaseDir = "",
    [switch]$ClusterMode,
    [ValidateSet("server", "worker", "host", "node", "")]
    [string]$ClusterRole = "",
    [string]$ClusterNodesJson = "",
    [ValidateSet("DiLoCo", "SyncDdpGloo", "")]
    [string]$SyncStrategy = "",
    [int]$SyncEverySteps = 0,
    [ValidateSet("Lan", "Ethernet", "")]
    [string]$ClusterNetworkMode = "",
    [switch]$FreshSession,
    [Alias("SessionId")]
    [string]$TrainingSessionId = "",
    [ValidateSet("auto", "data_parallel", "pipeline_model_parallel", "hybrid", "")]
    [string]$ParallelismMode = "",
    [switch]$RequireCluster
)

$ErrorActionPreference = "Stop"

$_trainingEnvHelper = Join-Path $PSScriptRoot "TrainingEnv.ps1"
if (Test-Path -LiteralPath $_trainingEnvHelper -PathType Leaf) {
    . $_trainingEnvHelper
} else {
    throw "Missing TrainingEnv.ps1 next to run-training.ps1 ($PSScriptRoot)"
}

# Top-level crash trap: guarantees ANY fatal startup error is written to training-status.json instead of silent dead-PID exit
trap {
    $errMsg = $_.Exception.Message
    $errLine = if ($_.InvocationInfo) { "line $($_.InvocationInfo.ScriptLineNumber): $($_.InvocationInfo.Line.Trim())" } else { "startup" }
    Disable-PersistedContinuousOnFailure -Reason "startup_error"
    try {
        $stTarget = if ($StatusPath) { $StatusPath } elseif ($StateDir) { Join-Path $StateDir "training-status.json" } else { "" }
        if ($stTarget) {
            $stParent = Split-Path -Parent $stTarget
            if ($stParent -and -not (Test-Path -LiteralPath $stParent)) { New-Item -ItemType Directory -Path $stParent -Force | Out-Null }
            $crashObj = [ordered]@{
                state       = "failed"
                stage       = "startup_error"
                stageDetail = "Training startup failed ($errLine): $errMsg"
                lastResult  = "Startup error: $errMsg"
                lastError   = "$errMsg ($errLine)"
                pid         = 0
                childPid    = 0
                updatedUtc  = ([DateTime]::UtcNow.ToString("o"))
                logTail     = @("[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] FATAL ($errLine): $errMsg")
            }
            $tmpCrash = "$stTarget.trap.$PID.tmp"
            [System.IO.File]::WriteAllText($tmpCrash, ($crashObj | ConvertTo-Json -Depth 4), [System.Text.UTF8Encoding]::new($false))
            Move-Item -LiteralPath $tmpCrash -Destination $stTarget -Force
        }
    } catch { }
    Write-Error "FATAL ($errLine): $errMsg"
    exit 1
}

if ([string]::IsNullOrWhiteSpace($BaseDir)) {
    if ($env:OFLO_TRAINING_DIR) {
        $BaseDir = $env:OFLO_TRAINING_DIR
    } elseif ($env:LOCAL_AIDE_TRAINING_DIR) {
        $BaseDir = $env:LOCAL_AIDE_TRAINING_DIR
    } elseif ($PSScriptRoot -and (
        (Test-Path -LiteralPath (Join-Path $PSScriptRoot "config.json")) -or
        (Test-Path -LiteralPath (Join-Path $PSScriptRoot ".venv")) -or
        (Test-Path -LiteralPath (Join-Path $PSScriptRoot "scripts"))
    )) {
        $BaseDir = $PSScriptRoot
    } else {
        $BaseDir = Join-Path $env:USERPROFILE "oflo\training"
    }
}
$env:OFLO_TRAINING_DIR = $BaseDir
$StateDir   = Join-Path $BaseDir "state"
$LogsDir    = Join-Path $BaseDir "logs"
$ReportsDir = Join-Path $BaseDir "reports"
$ScriptsDir = Join-Path $BaseDir "scripts"
$ConfigPath = Join-Path $BaseDir "config.json"

$ContinuousModeFile = Join-Path $StateDir "continuous-mode.json"
$ContinuousMetricsFile = Join-Path $StateDir "continuous-metrics.json"
$PendingPromotionFile = Join-Path $StateDir "pending-promotion.json"
$StopFlagFile = Join-Path $StateDir "stop-requested.flag"
$PauseForQueryFile = Join-Path $StateDir "pause-for-query.json"
$ActiveModelFile = Join-Path $StateDir "active-model.json"
$RunLockFile = Join-Path $StateDir "run-lock.json"
$AdaptersDir = Join-Path $BaseDir "adapters"
$script:LastChildExitCode = 0
$script:LastChildErrorLine = ""
$script:EvalOllamaProc = $null
$script:OwnsRunLock = $false
$script:ContinuousDisabledByRun = $false
$EvalOllamaPort = 11439
$DefaultEngineDir = if ($env:OFLO_ENGINE_DIR) { $env:OFLO_ENGINE_DIR } else { Join-Path $env:USERPROFILE "local-aide\engine" }
$EngineConfigPath = Join-Path $DefaultEngineDir "engine-config.json"
$SwitchEngineScript = Join-Path $DefaultEngineDir "switch-engine.mjs"
$MaxConsecRejections = 3
$CWarnFreeGb = 40.0

foreach ($dir in @($BaseDir, $StateDir, $LogsDir, $ReportsDir)) {
    if (-not (Test-Path $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
}

# Load config.json defaults
$PythonExe       = Join-Path $BaseDir ".venv\Scripts\python.exe"
$HfHome          = Join-Path $BaseDir "hf-cache"
$StatusPath      = Join-Path $StateDir "training-status.json"
$TrainJsonl      = Join-Path $BaseDir "datasets\train.jsonl"
$OllamaLiveTag   = "local-model:latest"
$OllamaBaseTag   = "local-model:base"
$OllamaCandTag   = "local-model:candidate"
$TrainingMethod  = "sft"
$SelectedDatasets = @()
$SelectedDatasetIds = @()
$BaseModelTag    = ""
$BaseModelDigest = ""
$ScheduleEnabled = $false
$WindowStartLocal = "08:00"
$WindowEndLocal   = "12:00"
$WindowDays       = @("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
$PauseOnActiveQuery = $true
$AutoDatasetPacks = $false
$ClusterTrainingEnabled  = $false
$EffectiveClusterRole    = "server"
$EffectiveSyncStrategy   = "DiLoCo"
$EffectiveSyncEverySteps = 8
$EffectiveClusterNetMode = "Lan"
$EffectiveCoordinatorUrl = ""
$EffectiveClusterNodes   = ""

if (Test-Path $ConfigPath) {
    try {
        $cfg = Get-Content -Path $ConfigPath -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($cfg.python_exe)           { $PythonExe     = Resolve-SafeTrainingPath ([string]$cfg.python_exe) $PythonExe -RequireFile }
        if ($cfg.hf_home)              { $HfHome        = Resolve-SafeTrainingPath ([string]$cfg.hf_home) (Join-Path $BaseDir "hf-cache") }
        if ($cfg.status_file)          { $StatusPath    = Resolve-SafeTrainingPath ([string]$cfg.status_file) (Join-Path $StateDir "training-status.json") }
        if ($cfg.dataset_train_path)   { $TrainJsonl    = Resolve-SafeTrainingPath ([string]$cfg.dataset_train_path) (Join-Path $BaseDir "datasets\train.jsonl") }
        if ($cfg.adapters_dir)         { $AdaptersDir   = Resolve-SafeTrainingPath ([string]$cfg.adapters_dir) (Join-Path $BaseDir "adapters") }
        if ($cfg.method)               { $TrainingMethod = ([string]$cfg.method).Trim().ToLowerInvariant() }
        elseif ($cfg.training_method)  { $TrainingMethod = ([string]$cfg.training_method).Trim().ToLowerInvariant() }
        if ($cfg.PSObject.Properties['auto_dataset_packs'] -and $null -ne $cfg.auto_dataset_packs) { $AutoDatasetPacks = [bool]$cfg.auto_dataset_packs }
        elseif ($cfg.PSObject.Properties['autoDatasetPacks'] -and $null -ne $cfg.autoDatasetPacks) { $AutoDatasetPacks = [bool]$cfg.autoDatasetPacks }
        if ($cfg.datasets)             { $SelectedDatasets = @($cfg.datasets) }
        elseif ($cfg.dataset_packs)    { $SelectedDatasets = @($cfg.dataset_packs) }
        $seenPackIds = New-Object 'System.Collections.Generic.HashSet[string]'
        $idList = New-Object 'System.Collections.Generic.List[string]'
        foreach ($dsItem in $SelectedDatasets) {
            $pidStr = ""
            if ($dsItem -is [string]) {
                $pidStr = $dsItem.Trim()
            } elseif ($null -ne $dsItem) {
                if ($dsItem.PSObject.Properties['packId'] -and $dsItem.packId) { $pidStr = ([string]$dsItem.packId).Trim() }
                elseif ($dsItem.PSObject.Properties['pack_id'] -and $dsItem.pack_id) { $pidStr = ([string]$dsItem.pack_id).Trim() }
                elseif ($dsItem.PSObject.Properties['id'] -and $dsItem.id) { $pidStr = ([string]$dsItem.id).Trim() }
            }
            if (-not [string]::IsNullOrWhiteSpace($pidStr) -and $seenPackIds.Add($pidStr)) {
                [void]$idList.Add($pidStr)
            }
        }
        $SelectedDatasetIds = @($idList.ToArray())
        if ($cfg.base_model_tag)       { $BaseModelTag = [string]$cfg.base_model_tag }
        elseif ($cfg.baseModelTag)     { $BaseModelTag = [string]$cfg.baseModelTag }
        elseif ($cfg.ollama_live_tag)  { $BaseModelTag = [string]$cfg.ollama_live_tag }
        if ($cfg.baseModelDigest)      { $BaseModelDigest = [string]$cfg.baseModelDigest }
        elseif ($cfg.base_model_digest){ $BaseModelDigest = [string]$cfg.base_model_digest }
        if ($BaseModelTag)             { $OllamaLiveTag = $BaseModelTag }
        elseif ($cfg.ollama_live_tag)  { $OllamaLiveTag = [string]$cfg.ollama_live_tag }
        if ($cfg.ollama_base_tag)      { $OllamaBaseTag = [string]$cfg.ollama_base_tag }
        elseif ($BaseModelTag)         { $OllamaBaseTag = "$BaseModelTag-base" }
        if ($cfg.ollama_candidate_tag) { $OllamaCandTag = [string]$cfg.ollama_candidate_tag }
        elseif ($BaseModelTag)         { $OllamaCandTag = "$BaseModelTag-candidate" }
        if ($cfg.eval_ollama_port)     { $EvalOllamaPort = [int]$cfg.eval_ollama_port }
        if ($cfg.engine_config_path)   { $EngineConfigPath = [string]$cfg.engine_config_path }
        if ($cfg.switch_engine_script) { $SwitchEngineScript = [string]$cfg.switch_engine_script }
        if ($cfg.max_consecutive_rejections) { $MaxConsecRejections = [int]$cfg.max_consecutive_rejections }
        if ($cfg.c_drive_warn_free_gb) { $CWarnFreeGb = [double]$cfg.c_drive_warn_free_gb }

        # Configurable local Training Schedule Window (flat keys or nested schedule object)
        $schedObj = if ($cfg.PSObject.Properties['schedule'] -and $null -ne $cfg.schedule) { $cfg.schedule } else { $null }
        if ($cfg.PSObject.Properties['schedule_enabled'] -and $null -ne $cfg.schedule_enabled) {
            $ScheduleEnabled = [bool]$cfg.schedule_enabled
        } elseif ($null -ne $schedObj -and $schedObj.PSObject.Properties['enabled'] -and $null -ne $schedObj.enabled) {
            $ScheduleEnabled = [bool]$schedObj.enabled
        }
        if ($cfg.PSObject.Properties['window_start_local'] -and $cfg.window_start_local) {
            $WindowStartLocal = ([string]$cfg.window_start_local).Trim()
        } elseif ($null -ne $schedObj -and $schedObj.PSObject.Properties['startTimeLocal'] -and $schedObj.startTimeLocal) {
            $WindowStartLocal = ([string]$schedObj.startTimeLocal).Trim()
        } elseif ($null -ne $schedObj -and $schedObj.PSObject.Properties['start_time_local'] -and $schedObj.start_time_local) {
            $WindowStartLocal = ([string]$schedObj.start_time_local).Trim()
        }
        if ($cfg.PSObject.Properties['window_end_local'] -and $cfg.window_end_local) {
            $WindowEndLocal = ([string]$cfg.window_end_local).Trim()
        } elseif ($null -ne $schedObj -and $schedObj.PSObject.Properties['endTimeLocal'] -and $schedObj.endTimeLocal) {
            $WindowEndLocal = ([string]$schedObj.endTimeLocal).Trim()
        } elseif ($null -ne $schedObj -and $schedObj.PSObject.Properties['end_time_local'] -and $schedObj.end_time_local) {
            $WindowEndLocal = ([string]$schedObj.end_time_local).Trim()
        }
        $rawDays = $null
        if ($cfg.PSObject.Properties['window_days'] -and $null -ne $cfg.window_days) { $rawDays = @($cfg.window_days) }
        elseif ($null -ne $schedObj -and $schedObj.PSObject.Properties['daysOfWeek'] -and $null -ne $schedObj.daysOfWeek) { $rawDays = @($schedObj.daysOfWeek) }
        elseif ($null -ne $schedObj -and $schedObj.PSObject.Properties['days_of_week'] -and $null -ne $schedObj.days_of_week) { $rawDays = @($schedObj.days_of_week) }
        if ($null -ne $rawDays) {
            $WindowDays = @($rawDays | ForEach-Object { ([string]$_).Trim() } | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
        }
        if ($cfg.PSObject.Properties['pause_on_active_query'] -and $null -ne $cfg.pause_on_active_query) {
            $PauseOnActiveQuery = [bool]$cfg.pause_on_active_query
        } elseif ($null -ne $schedObj -and $schedObj.PSObject.Properties['pauseOnActiveQuery'] -and $null -ne $schedObj.pauseOnActiveQuery) {
            $PauseOnActiveQuery = [bool]$schedObj.pauseOnActiveQuery
        } elseif ($null -ne $schedObj -and $schedObj.PSObject.Properties['pause_on_active_query'] -and $null -ne $schedObj.pause_on_active_query) {
            $PauseOnActiveQuery = [bool]$schedObj.pause_on_active_query
        }

        # Multi-GPU / Multi-PC Cluster Training config (supports clusterTraining, cluster_training, and cluster.training)
        $clusterObj = if ($cfg.PSObject.Properties['cluster'] -and $null -ne $cfg.cluster) { $cfg.cluster } else { $null }
        $clusterTrainObj = $null
        if ($cfg.PSObject.Properties['clusterTraining'] -and $null -ne $cfg.clusterTraining) {
            $clusterTrainObj = $cfg.clusterTraining
        } elseif ($cfg.PSObject.Properties['cluster_training'] -and $null -ne $cfg.cluster_training) {
            $clusterTrainObj = $cfg.cluster_training
        } elseif ($null -ne $clusterObj -and $clusterObj.PSObject.Properties['training'] -and $null -ne $clusterObj.training) {
            $clusterTrainObj = $clusterObj.training
        }
        if ($null -ne $clusterObj) {
            if ($clusterObj.PSObject.Properties['nodeMode'] -and $clusterObj.nodeMode) {
                $EffectiveClusterRole = ([string]$clusterObj.nodeMode).Trim()
            } elseif ($clusterObj.PSObject.Properties['isCoordinator'] -and ($clusterObj.isCoordinator -eq $false)) {
                $EffectiveClusterRole = "worker"
            }
            if ($clusterObj.PSObject.Properties['networkLinkMode'] -and $clusterObj.networkLinkMode) {
                $EffectiveClusterNetMode = ([string]$clusterObj.networkLinkMode).Trim()
            }
            if ($clusterObj.PSObject.Properties['coordinatorPort'] -and $clusterObj.coordinatorPort) {
                $EffectiveCoordinatorUrl = "http://127.0.0.1:$([int]$clusterObj.coordinatorPort)"
            }
        }
        # Rust-projected top-level cluster fields in training/config.json
        if ($cfg.PSObject.Properties['clusterNodeMode'] -and $cfg.clusterNodeMode) {
            $EffectiveClusterRole = ([string]$cfg.clusterNodeMode).Trim()
        } elseif ($cfg.PSObject.Properties['cluster_node_mode'] -and $cfg.cluster_node_mode) {
            $EffectiveClusterRole = ([string]$cfg.cluster_node_mode).Trim()
        }
        if ($cfg.PSObject.Properties['clusterNetworkLinkMode'] -and $cfg.clusterNetworkLinkMode) {
            $EffectiveClusterNetMode = ([string]$cfg.clusterNetworkLinkMode).Trim()
        } elseif ($cfg.PSObject.Properties['cluster_network_link_mode'] -and $cfg.cluster_network_link_mode) {
            $EffectiveClusterNetMode = ([string]$cfg.cluster_network_link_mode).Trim()
        }
        if ($null -ne $clusterTrainObj) {
            if ($clusterTrainObj.PSObject.Properties['enabled'] -and $null -ne $clusterTrainObj.enabled) {
                $ClusterTrainingEnabled = [bool]$clusterTrainObj.enabled
            }
            # Respect Rust-projected top-level clusterNodeMode / clusterNetworkLinkMode over stale nested keys
            $hasTopLevelRole = ($cfg.PSObject.Properties['clusterNodeMode'] -and $cfg.clusterNodeMode) -or ($cfg.PSObject.Properties['cluster_node_mode'] -and $cfg.cluster_node_mode)
            if (-not $hasTopLevelRole) {
                if ($clusterTrainObj.PSObject.Properties['role'] -and $clusterTrainObj.role) {
                    $EffectiveClusterRole = ([string]$clusterTrainObj.role).Trim()
                } elseif ($clusterTrainObj.PSObject.Properties['nodeMode'] -and $clusterTrainObj.nodeMode) {
                    $EffectiveClusterRole = ([string]$clusterTrainObj.nodeMode).Trim()
                }
            }
            if ($clusterTrainObj.PSObject.Properties['syncStrategy'] -and $clusterTrainObj.syncStrategy) {
                $EffectiveSyncStrategy = ([string]$clusterTrainObj.syncStrategy).Trim()
            } elseif ($clusterTrainObj.PSObject.Properties['sync_strategy'] -and $clusterTrainObj.sync_strategy) {
                $EffectiveSyncStrategy = ([string]$clusterTrainObj.sync_strategy).Trim()
            }
            if ($clusterTrainObj.PSObject.Properties['syncEverySteps'] -and $null -ne $clusterTrainObj.syncEverySteps) {
                $sSteps = [int]$clusterTrainObj.syncEverySteps
                if ($sSteps -gt 0) { $EffectiveSyncEverySteps = $sSteps }
            } elseif ($clusterTrainObj.PSObject.Properties['sync_every_steps'] -and $null -ne $clusterTrainObj.sync_every_steps) {
                $sSteps = [int]$clusterTrainObj.sync_every_steps
                if ($sSteps -gt 0) { $EffectiveSyncEverySteps = $sSteps }
            }
            $hasTopLevelNet = ($cfg.PSObject.Properties['clusterNetworkLinkMode'] -and $cfg.clusterNetworkLinkMode) -or ($cfg.PSObject.Properties['cluster_network_link_mode'] -and $cfg.cluster_network_link_mode)
            if (-not $hasTopLevelNet) {
                if ($clusterTrainObj.PSObject.Properties['networkLinkMode'] -and $clusterTrainObj.networkLinkMode) {
                    $EffectiveClusterNetMode = ([string]$clusterTrainObj.networkLinkMode).Trim()
                } elseif ($clusterTrainObj.PSObject.Properties['network_link_mode'] -and $clusterTrainObj.network_link_mode) {
                    $EffectiveClusterNetMode = ([string]$clusterTrainObj.network_link_mode).Trim()
                }
            }
            if ($clusterTrainObj.PSObject.Properties['coordinatorUrl'] -and $clusterTrainObj.coordinatorUrl) {
                $EffectiveCoordinatorUrl = ([string]$clusterTrainObj.coordinatorUrl).Trim()
            } elseif ($clusterTrainObj.PSObject.Properties['coordinator_url'] -and $clusterTrainObj.coordinator_url) {
                $EffectiveCoordinatorUrl = ([string]$clusterTrainObj.coordinator_url).Trim()
            }
            if ($clusterTrainObj.PSObject.Properties['nodes'] -and $null -ne $clusterTrainObj.nodes) {
                $EffectiveClusterNodes = (@($clusterTrainObj.nodes) | ConvertTo-Json -Depth 8 -Compress)
            }
        }
    } catch {
        Write-Output "[run-training] Warning: failed to parse config.json, using defaults: $($_.Exception.Message)"
    }
}
if (-not [string]::IsNullOrWhiteSpace($WindowStart)) { $WindowStartLocal = $WindowStart.Trim(); $ScheduleEnabled = $true }
if (-not [string]::IsNullOrWhiteSpace($WindowEnd))   { $WindowEndLocal   = $WindowEnd.Trim();   $ScheduleEnabled = $true }

# Auto-discover local CUDA training venv when configured python_exe does not exist on this PC
$PythonExe = Resolve-TrainingPythonExe -ConfiguredPath $PythonExe -BaseTrainingDir $BaseDir

$IsClusterTraining = [bool]($ClusterMode -or $ClusterTrainingEnabled)
if (-not [string]::IsNullOrWhiteSpace($ClusterRole))        { $EffectiveClusterRole = $ClusterRole.Trim() }
if (-not [string]::IsNullOrWhiteSpace($SyncStrategy))       { $EffectiveSyncStrategy = $SyncStrategy.Trim() }
if ($SyncEverySteps -gt 0)                                   { $EffectiveSyncEverySteps = $SyncEverySteps }
if (-not [string]::IsNullOrWhiteSpace($ClusterNetworkMode)) { $EffectiveClusterNetMode = $ClusterNetworkMode.Trim() }
if (-not [string]::IsNullOrWhiteSpace($ClusterNodesJson))   { $EffectiveClusterNodes = $ClusterNodesJson }
if ([string]::IsNullOrWhiteSpace($EffectiveClusterNodes) -and -not [string]::IsNullOrWhiteSpace($env:OFLO_CLUSTER_NODES_FILE)) {
    $envNodesPath = $env:OFLO_CLUSTER_NODES_FILE.Trim()
    if (Test-Path -LiteralPath $envNodesPath) {
        $EffectiveClusterNodes = "@$envNodesPath"
    }
}

# Scope checkpoints, metrics, active-model, and adapters by baseModelDigest so switching Ollama models never mixes weights
if (-not [string]::IsNullOrWhiteSpace($BaseModelDigest)) {
    $digestKey = (($BaseModelDigest.Trim().ToLowerInvariant() -replace '^sha256:', '') -replace '[^a-z0-9_-]+', '')
    if ($digestKey.Length -gt 16) { $digestKey = $digestKey.Substring(0, 16) }
    if (-not [string]::IsNullOrWhiteSpace($digestKey)) {
        $scopedStateDir = Join-Path (Join-Path $StateDir "by-digest") $digestKey
        if (-not (Test-Path $scopedStateDir)) { New-Item -ItemType Directory -Path $scopedStateDir -Force | Out-Null }
        $ContinuousMetricsFile = Join-Path $scopedStateDir "continuous-metrics.json"
        $PendingPromotionFile  = Join-Path $scopedStateDir "pending-promotion.json"
        $ActiveModelFile       = Join-Path $scopedStateDir "active-model.json"
        $AdaptersDir           = Join-Path (Join-Path $AdaptersDir "by-digest") $digestKey
    }
}
$EvalOllamaUrl = "http://127.0.0.1:$EvalOllamaPort"

$StatusParent = Split-Path -Parent $StatusPath
if ($StatusParent -and -not (Test-Path $StatusParent)) {
    New-Item -ItemType Directory -Path $StatusParent -Force | Out-Null
}

$RunStamp    = (Get-Date).ToString("yyyyMMdd-HHmmss")
$LogPath     = Join-Path $LogsDir "train-$RunStamp.log"
$RunStartDt  = [DateTime]::UtcNow
$StartedUtc  = $RunStartDt.ToString("o")

$script:LogTail            = New-Object 'System.Collections.Generic.List[string]'
$script:ActiveChildProcess = $null
$script:SpawnedChildPids   = New-Object 'System.Collections.Generic.HashSet[int]'
$script:AnsiRegex          = [regex]'\x1B\[[0-9;?]*[ -/]*[@-~]'
$script:LastTailFlush      = [DateTime]::MinValue
$script:LastHeartbeatWrite = [DateTime]::MinValue
$script:CrashBackoffSec    = @(15, 45, 120)
$script:MaxCrashRetries    = 3
$script:LastErrorMsg       = ""
$script:LastErrorStage     = ""
$script:RecoveryAction     = "none"
$script:WakeLockActive     = $false

# P/Invoke guard so Windows never enters sleep mid-epoch
if (-not ([System.Management.Automation.PSTypeName]'Win32.PowerGuard').Type) {
    try {
        Add-Type -Namespace Win32 -Name PowerGuard -MemberDefinition @'
[System.Runtime.InteropServices.DllImport("kernel32.dll", CharSet = System.Runtime.InteropServices.CharSet.Auto, SetLastError = true)]
public static extern uint SetThreadExecutionState(uint esFlags);
'@ -ErrorAction SilentlyContinue
    } catch { }
}

function Enable-SystemWakeLock {
    if ($DryRun) { return }
    try {
        $ES_CONTINUOUS = [uint32]2147483648
        $ES_SYSTEM_REQUIRED = [uint32]1
        [void][Win32.PowerGuard]::SetThreadExecutionState($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED)
        $script:WakeLockActive = $true
    } catch { }
}

function Disable-SystemWakeLock {
    if (-not $script:WakeLockActive) { return }
    try {
        $ES_CONTINUOUS = [uint32]2147483648
        [void][Win32.PowerGuard]::SetThreadExecutionState($ES_CONTINUOUS)
        $script:WakeLockActive = $false
    } catch { }
}

function Update-RunLockHeartbeat {
    param([switch]$Force)
    if (-not $script:OwnsRunLock) { return }
    $nowUtc = [DateTime]::UtcNow
    if (-not $Force -and ($nowUtc - $script:LastHeartbeatWrite).TotalSeconds -lt 30) { return }
    try {
        $myStart = (Get-Process -Id $PID).StartTime.ToUniversalTime().ToString("o")
        $lkObj = [ordered]@{
            pid              = $PID
            startUtc         = $myStart
            startedUtc       = $StartedUtc
            lastHeartbeatUtc = $nowUtc.ToString("o")
        }
        $tmpLk = "$RunLockFile.tmp.$PID"
        [System.IO.File]::WriteAllText($tmpLk, ($lkObj | ConvertTo-Json -Compress), [System.Text.UTF8Encoding]::new($false))
        Move-Item -LiteralPath $tmpLk -Destination $RunLockFile -Force
        $script:LastHeartbeatWrite = $nowUtc
    } catch { }
}

function Strip-Ansi {
    param([string]$Text)
    if ($null -eq $Text) { return "" }
    $s = $script:AnsiRegex.Replace($Text, "")
    $s = $s -replace "`r", ""
    return $s.TrimEnd()
}

function Add-LogTailLine {
    param([string]$Line)
    if ([string]::IsNullOrWhiteSpace($Line)) { return }
    $clean = $Line
    if ($clean.Length -gt 240) { $clean = $clean.Substring(0, 237) + "..." }
    $script:LogTail.Add($clean)
    while ($script:LogTail.Count -gt 16) {
        $script:LogTail.RemoveAt(0)
    }
}

function Write-Log {
    param(
        [string]$Message,
        [switch]$NoTail
    )
    $clean = Strip-Ansi $Message
    if ([string]::IsNullOrWhiteSpace($clean)) { return }
    $line = "[{0}] {1}" -f (Get-Date).ToString("yyyy-MM-dd HH:mm:ss"), $clean
    try { [Console]::Out.WriteLine($line) } catch { }
    try {
        [System.IO.File]::AppendAllText($LogPath, $line + [Environment]::NewLine, [System.Text.UTF8Encoding]::new($false))
    } catch { }
    if (-not $NoTail) {
        Add-LogTailLine $line
    }
}

function Convert-JsonObjectToOrdered {
    param($Obj)
    $ht = [ordered]@{}
    if ($null -eq $Obj) { return $ht }
    foreach ($p in $Obj.PSObject.Properties) {
        $ht[$p.Name] = $p.Value
    }
    return $ht
}

function Read-TrainingStatus {
    if (Test-Path $StatusPath) {
        for ($i = 0; $i -lt 5; $i++) {
            try {
                $raw = [System.IO.File]::ReadAllText($StatusPath, [System.Text.UTF8Encoding]::new($false))
                if (-not [string]::IsNullOrWhiteSpace($raw)) {
                    return ($raw | ConvertFrom-Json)
                }
            } catch {
                Start-Sleep -Milliseconds 30
            }
        }
    }
    return $null
}

function Invoke-StatusWriterPatch {
    param([string]$TargetFile, [hashtable]$Fields, [switch]$NoTimestamp)
    $swScript = Join-Path $ScriptsDir "status_writer.py"
    if ((Test-Path -LiteralPath $PythonExe) -and (Test-Path -LiteralPath $swScript)) {
        $tmpPatch = Join-Path $StateDir ("patch.$PID." + [Guid]::NewGuid().ToString("N") + ".json")
        try {
            $patchJson = $Fields | ConvertTo-Json -Depth 12 -Compress
            [System.IO.File]::WriteAllText($tmpPatch, $patchJson, [System.Text.UTF8Encoding]::new($false))
            $argsList = @("-B", $swScript, "--file", $TargetFile, "--patch-json", "@$tmpPatch")
            if ($NoTimestamp) { $argsList += "--no-timestamp" }
            & $PythonExe @argsList | Out-Null
            if ($LASTEXITCODE -eq 0) { return $true }
        } finally {
            if (Test-Path -LiteralPath $tmpPatch) { Remove-Item -LiteralPath $tmpPatch -Force -ErrorAction SilentlyContinue }
        }
    }
    return $false
}

function Update-TrainingStatus {
    param([hashtable]$Fields = @{}, [switch]$IncludeLogTail)
    $patch = @{}
    foreach ($key in $Fields.Keys) { $patch[$key] = $Fields[$key] }
    if ($IncludeLogTail) { $patch["logTail"] = @($script:LogTail.ToArray()) }
    $patch["elapsedSec"] = [math]::Round(([DateTime]::UtcNow - $RunStartDt).TotalSeconds, 1)
    foreach ($arrKey in @("lossHistory", "lossStepIndices", "testingLossHistory", "testingLossStepIndices", "evalLossHistory", "logTail", "diskWarnings", "datasets", "participatingNodes", "participating_nodes")) {
        if ($patch.ContainsKey($arrKey) -and $null -ne $patch[$arrKey]) { $patch[$arrKey] = @($patch[$arrKey]) }
    }
    if (Invoke-StatusWriterPatch -TargetFile $StatusPath -Fields $patch) { Update-RunLockHeartbeat; return }
    $data = Convert-JsonObjectToOrdered (Read-TrainingStatus)
    foreach ($key in $patch.Keys) { $data[$key] = $patch[$key] }
    $data["updatedUtc"] = [DateTime]::UtcNow.ToString("o")
    $json = $data | ConvertTo-Json -Depth 12
    $tmpPath = "$StatusPath.tmp.$PID.$([DateTime]::UtcNow.Ticks)"
    try {
        [System.IO.File]::WriteAllText($tmpPath, $json, [System.Text.UTF8Encoding]::new($false))
        Move-Item -Path $tmpPath -Destination $StatusPath -Force
    } finally {
        if (Test-Path $tmpPath) { Remove-Item -Path $tmpPath -Force -ErrorAction SilentlyContinue }
    }
    Update-RunLockHeartbeat
}

function Format-WindowsArg {
    param([string]$Arg)
    if ($null -eq $Arg -or $Arg.Length -eq 0) { return '""' }
    if ($Arg -notmatch '[\s"]') { return $Arg }
    $sb = New-Object System.Text.StringBuilder
    [void]$sb.Append('"')
    $bsCount = 0
    for ($i = 0; $i -lt $Arg.Length; $i++) {
        $ch = $Arg[$i]
        if ($ch -eq '\') {
            $bsCount++
        } elseif ($ch -eq '"') {
            [void]$sb.Append('\', $bsCount * 2 + 1)
            [void]$sb.Append('"')
            $bsCount = 0
        } else {
            if ($bsCount -gt 0) {
                [void]$sb.Append('\', $bsCount)
                $bsCount = 0
            }
            [void]$sb.Append($ch)
        }
    }
    if ($bsCount -gt 0) { [void]$sb.Append('\', $bsCount * 2) }
    [void]$sb.Append('"')
    return $sb.ToString()
}

function Stop-ActiveChild {
    $proc = $script:ActiveChildProcess
    if ($null -ne $proc) {
        try {
            if (-not $proc.HasExited) {
                $cid = $proc.Id
                Write-Log "Terminating active child process PID=$cid ..."
                try {
                    [void](Start-Process -FilePath "taskkill.exe" -ArgumentList @("/T", "/F", "/PID", "$cid") -NoNewWindow -PassThru -Wait -ErrorAction SilentlyContinue)
                } catch { }
                try {
                    if (-not $proc.HasExited) { $proc.Kill() }
                } catch { }
                [void]$script:SpawnedChildPids.Remove($cid)
            }
        } catch { }
        try { $proc.Dispose() } catch { }
        $script:ActiveChildProcess = $null
    }
    if ($script:SpawnedChildPids.Count -gt 0) {
        $tracked = @($script:SpawnedChildPids)
        foreach ($orphanPid in $tracked) {
            try {
                $orphanProc = Get-Process -Id $orphanPid -ErrorAction SilentlyContinue
                if ($null -ne $orphanProc) {
                    Write-Log "Reaping orphan child process PID=$orphanPid ($($orphanProc.ProcessName))..."
                    [void](Start-Process -FilePath "taskkill.exe" -ArgumentList @("/T", "/F", "/PID", "$orphanPid") -NoNewWindow -PassThru -Wait -ErrorAction SilentlyContinue)
                }
            } catch { }
            [void]$script:SpawnedChildPids.Remove($orphanPid)
        }
    }
}

function Get-CrashBackoffSeconds {
    param([int]$Attempt = 1)
    $schedule = $script:CrashBackoffSec
    if ($null -eq $schedule -or $schedule.Count -eq 0) { return 15 }
    $idx = [Math]::Min([Math]::Max(0, $Attempt - 1), $schedule.Count - 1)
    return [int]$schedule[$idx]
}

function Wait-ForGpuVramFree {
    param(
        [int]$MinFreeMiB = 18000,
        [int]$MaxChecks = 10,
        [int]$IntervalSec = 2,
        [switch]$ThrowOnTimeout
    )
    $effectiveMin = $MinFreeMiB
    for ($vi = 0; $vi -lt $MaxChecks; $vi++) {
        try {
            $rawNv = (& nvidia-smi --query-gpu=memory.free,memory.total --format=csv,noheader,nounits 2>$null | Select-Object -First 1)
            if ($null -eq $rawNv) { return $true }
            $parts = ([string]$rawNv).Split(',')
            $freeMiB = 0
            $totalMiB = 0
            if ($parts.Count -ge 1 -and [int]::TryParse($parts[0].Trim(), [ref]$freeMiB)) {
                if ($parts.Count -ge 2 -and [int]::TryParse($parts[1].Trim(), [ref]$totalMiB) -and $totalMiB -gt 0) {
                    # Scale VRAM free floor to the actual GPU size (e.g. 16 GB RTX 5080 has 16303 MiB total,
                    # so demanding 18000 MiB would always abort even when idle). Keep ~55% free threshold.
                    $scaledMin = [int][Math]::Floor($totalMiB * 0.55)
                    $effectiveMin = [Math]::Min($MinFreeMiB, $scaledMin)
                }
                if ($freeMiB -ge $effectiveMin) {
                    Write-Log "VRAM ready: ${freeMiB} MiB free (>= ${effectiveMin} MiB)"
                    return $true
                }
                Write-Log "Waiting for GPU VRAM release (${freeMiB} MiB free < ${effectiveMin} MiB)..."
            } else {
                return $true
            }
        } catch {
            return $true
        }
        Start-Sleep -Seconds $IntervalSec
    }
    if ($ThrowOnTimeout) {
        throw "GPU VRAM did not clear above ${effectiveMin} MiB after draining; aborting to avoid driver crash."
    }
    Write-Log "WARN: GPU VRAM stayed below ${effectiveMin} MiB after $MaxChecks checks; continuing cautiously."
    return $false
}

function Wait-InterruptibleBackoff {
    param([int]$Seconds)
    $remaining = [Math]::Max(0, $Seconds)
    while ($remaining -gt 0) {
        if ((Test-PauseForQueryRequested) -or (Test-Path -LiteralPath $StopFlagFile) -or -not (Test-ContinuousEnabled) -or (Test-OutsideTrainingWindow)) {
            return $false
        }
        $slice = [Math]::Min(2, $remaining)
        Start-Sleep -Seconds $slice
        $remaining -= $slice
    }
    return $true
}

function Invoke-ProcessClean {
    param(
        [string]$Tag,
        [string]$FilePath,
        [string[]]$ArgumentList,
        [hashtable]$ExtraEnv = @{},
        [int]$TimeoutSec = 3600,
        [switch]$IgnoreExitCode,
        [switch]$UpdateChildPid
    )

    $effectiveTimeoutSec = if ($TimeoutSec -gt 0) { $TimeoutSec } else { 3600 }
    $deadlineUtc = [DateTime]::UtcNow.AddSeconds($effectiveTimeoutSec)

    $psi = [System.Diagnostics.ProcessStartInfo]::new()
    $psi.FileName = $FilePath
    $psi.Arguments = (($ArgumentList | ForEach-Object { Format-WindowsArg ([string]$_) }) -join ' ')
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $true
    $psi.StandardOutputEncoding = [System.Text.UTF8Encoding]::new($false)
    $psi.StandardErrorEncoding = [System.Text.UTF8Encoding]::new($false)

    # Clean PATH (strip Cua mount points and prepend venv Scripts)
    $cleanPathParts = @()
    $venvScripts = Split-Path -Parent $PythonExe
    if ($venvScripts -and (Test-Path $venvScripts)) { $cleanPathParts += $venvScripts }
    foreach ($seg in ($env:PATH -split ';')) {
        if ($seg -and ($seg -notmatch 'Cua') -and ($seg -ne $venvScripts)) {
            $cleanPathParts += $seg
        }
    }
    $psi.EnvironmentVariables["PATH"] = ($cleanPathParts -join ';')

    # Force UTF-8 / ASCII progress bars / short HF timeouts for all Python subprocesses
    $isPythonChild = ($FilePath -match 'python(\.exe)?$')
    if ($isPythonChild) {
        $psi.EnvironmentVariables["PYTHONUTF8"] = "1"
        $psi.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8"
        $psi.EnvironmentVariables["TQDM_ASCII"] = " 123456789#"
        $psi.EnvironmentVariables["HF_HUB_ETAG_TIMEOUT"] = "10"
        $psi.EnvironmentVariables["HF_HUB_DOWNLOAD_TIMEOUT"] = "25"
    }

    foreach ($k in $ExtraEnv.Keys) {
        $psi.EnvironmentVariables[$k] = [string]$ExtraEnv[$k]
    }

    $proc = [System.Diagnostics.Process]::new()
    $proc.StartInfo = $psi
    if (-not $proc.Start()) {
        throw "$Tag failed to start process: $FilePath"
    }

    if ($UpdateChildPid) {
        $script:ActiveChildProcess = $proc
        [void]$script:SpawnedChildPids.Add($proc.Id)
        Update-TrainingStatus -Fields @{ childPid = $proc.Id } -IncludeLogTail
    }

    $lastErr = ""
    $dirtyTail = $false
    $timedOut = $false
    $code = -1

    try {
        $outTask = $proc.StandardOutput.ReadLineAsync()
        $errTask = $proc.StandardError.ReadLineAsync()

        while ($null -ne $outTask -or $null -ne $errTask) {
            if ([DateTime]::UtcNow -ge $deadlineUtc) {
                $timedOut = $true
                $cid = $proc.Id
                $lastErr = "$Tag timed out after ${effectiveTimeoutSec}s; killing process tree PID=$cid"
                Write-Log "ERROR: $lastErr"
                try {
                    [void](Start-Process -FilePath "taskkill.exe" -ArgumentList @("/T", "/F", "/PID", "$cid") -NoNewWindow -PassThru -Wait -ErrorAction SilentlyContinue)
                } catch { }
                try { if (-not $proc.HasExited) { $proc.Kill() } } catch { }
                break
            }

            $pending = New-Object 'System.Collections.Generic.List[System.Threading.Tasks.Task]'
            if ($null -ne $outTask) { [void]$pending.Add($outTask) }
            if ($null -ne $errTask) { [void]$pending.Add($errTask) }
            $any = [System.Threading.Tasks.Task]::WhenAny($pending.ToArray())
            [void]$any.Wait(250)

            if ($null -ne $outTask -and $outTask.IsCompleted) {
                $line = $outTask.GetAwaiter().GetResult()
                if ($null -eq $line) {
                    $outTask = $null
                } else {
                    $clean = Strip-Ansi $line
                    if (-not [string]::IsNullOrWhiteSpace($clean)) {
                        Write-Log "[$Tag] $clean"
                        $dirtyTail = $true
                        if ($clean -match '(Error:|Exception:|FATAL|ERROR:|Traceback)') { $lastErr = $clean }
                    }
                    $outTask = $proc.StandardOutput.ReadLineAsync()
                }
            }

            if ($null -ne $errTask -and $errTask.IsCompleted) {
                $line = $errTask.GetAwaiter().GetResult()
                if ($null -eq $line) {
                    $errTask = $null
                } else {
                    $clean = Strip-Ansi $line
                    if (-not [string]::IsNullOrWhiteSpace($clean)) {
                        if (($Tag -in @('train_lora', 'continuous_trainer')) -and $clean -match 'Loading weights:\s*(\d+)%.*?(\d+/\d+)') {
                            $loadPct = [int]$Matches[1]
                            $loadFrac = $Matches[2]
                            $script:PendingLoadFields = @{
                                stageDetail = "Loading local GGUF weights: $loadPct% ($loadFrac)"
                                progressPct = [Math]::Round($loadPct * 0.20, 1)
                            }
                            $dirtyTail = $true
                        } elseif ($clean -match '^remark:\s*<unknown>:') {
                            # Skip noisy Triton/LLVM PTXAS remark spam in dashboard logTail
                        } else {
                            Write-Log "[$Tag] $clean"
                            $dirtyTail = $true
                        }
                        if ($clean -match '(Error:|Exception:|FATAL|ERROR:|Traceback|RuntimeError|ValueError|StopIteration|ModuleNotFoundError|FileNotFoundError)') {
                            $lastErr = $clean
                        }
                    }
                    $errTask = $proc.StandardError.ReadLineAsync()
                }
            }

            if ($dirtyTail -and (([DateTime]::UtcNow - $script:LastTailFlush).TotalMilliseconds -ge 750)) {
                if ($script:PendingLoadFields) {
                    Update-TrainingStatus -Fields $script:PendingLoadFields
                    $script:PendingLoadFields = $null
                } elseif (-not $UpdateChildPid) {
                    Update-TrainingStatus -IncludeLogTail
                }
                Update-RunLockHeartbeat
                $script:LastTailFlush = [DateTime]::UtcNow
                $dirtyTail = $false
            }
        }

        if ($timedOut) {
            $code = 124
        } else {
            if (-not $proc.WaitForExit(3000)) {
                try {
                    [void](Start-Process -FilePath "taskkill.exe" -ArgumentList @("/T", "/F", "/PID", "$($proc.Id)") -NoNewWindow -PassThru -Wait -ErrorAction SilentlyContinue)
                } catch { }
                try { if (-not $proc.HasExited) { $proc.Kill() } } catch { }
                $code = 124
            } else {
                $code = $proc.ExitCode
            }
        }
    } finally {
        if ($UpdateChildPid) {
            $trackedId = $null
            try { $trackedId = $proc.Id } catch { }
            if (-not $proc.HasExited) {
                Stop-ActiveChild
            } else {
                $script:ActiveChildProcess = $null
                if ($null -ne $trackedId) { [void]$script:SpawnedChildPids.Remove([int]$trackedId) }
                try { $proc.Dispose() } catch { }
            }
            Update-TrainingStatus -Fields @{ childPid = 0 } -IncludeLogTail
        } else {
            try {
                if (-not $proc.HasExited) {
                    [void](Start-Process -FilePath "taskkill.exe" -ArgumentList @("/T", "/F", "/PID", "$($proc.Id)") -NoNewWindow -PassThru -Wait -ErrorAction SilentlyContinue)
                    if (-not $proc.HasExited) { $proc.Kill() }
                }
                $proc.Dispose()
            } catch { }
        }
    }

    if ($dirtyTail) {
        Update-TrainingStatus -IncludeLogTail
        $script:LastTailFlush = [DateTime]::UtcNow
    }

    $script:LastChildExitCode = $code
    $script:LastChildErrorLine = $lastErr
    if (-not $IgnoreExitCode -and $code -ne 0) {
        if ($lastErr) { throw "$Tag failed (exit $code): $lastErr" }
        throw "$Tag exited with code $code"
    }
}

function Test-ContinuousEnabled {
    if ($script:ContinuousDisabledByRun) { return $false }
    if ($Continuous) { return $true }
    if (Test-Path -LiteralPath $ContinuousModeFile) {
        try {
            $cm = Get-Content -LiteralPath $ContinuousModeFile -Raw -Encoding UTF8 | ConvertFrom-Json
            if ($null -ne $cm -and $cm.continuousEnabled -eq $true) { return $true }
        } catch { }
    }
    return $false
}

function Set-ContinuousModeState([bool]$Enabled, [string]$PauseReason = "") {
    if (-not $Enabled) { $script:ContinuousDisabledByRun = $true }
    try {
        $obj = [ordered]@{
            continuousEnabled = $Enabled
            updatedUtc        = [DateTimeOffset]::UtcNow.ToString("o")
        }
        if ($PauseReason) { $obj["pauseReason"] = $PauseReason }
        $tmp = "$ContinuousModeFile.tmp.$PID"
        [System.IO.File]::WriteAllText($tmp, ($obj | ConvertTo-Json -Depth 4), [System.Text.UTF8Encoding]::new($false))
        Move-Item -LiteralPath $tmp -Destination $ContinuousModeFile -Force
    } catch { }
}

function Get-EngineMode {
    if (Test-Path -LiteralPath $EngineConfigPath) {
        try {
            $ec = Get-Content -LiteralPath $EngineConfigPath -Raw -Encoding UTF8 | ConvertFrom-Json
            if ($ec.mode) { return [string]$ec.mode }
        } catch { }
    }
    return "oflo-engine"
}

function Write-DiskWarningIfLow {
    try {
        $cFreeGb = [math]::Round((Get-PSDrive -Name C -ErrorAction Stop).Free / 1GB, 1)
        if ($cFreeGb -lt $CWarnFreeGb) {
            $w = ("LOW_DISK (C:\): {0:N1} GB free < {1:N1} GB threshold (existing Ollama blobs left untouched)." -f $cFreeGb, $CWarnFreeGb)
            Write-Log "DISK_WARN $w"
            return @($w)
        }
    } catch { }
    return @()
}

function Invoke-PyStep {
    param([string]$Tag, [string[]]$PyArgs, [int]$TimeoutSec = 1800)
    $pyEnv = @{
        "OFLO_TRAINING_DIR"               = $BaseDir
        "HF_HOME"                         = $HfHome
        "HUGGINGFACE_HUB_CACHE"           = (Join-Path $HfHome "hub")
        "HF_DATASETS_CACHE"               = (Join-Path $HfHome "datasets")
        "HF_HUB_DISABLE_SYMLINKS_WARNING" = "1"
        "HF_HUB_DISABLE_TELEMETRY"        = "1"
        "HF_HUB_DOWNLOAD_TIMEOUT"         = "25"
        "HF_HUB_ETAG_TIMEOUT"             = "10"
        "TOKENIZERS_PARALLELISM"          = "false"
        "TQDM_ASCII"                      = " 123456789#"
        "PYTHONUNBUFFERED"                = "1"
        "PYTHONUTF8"                      = "1"
        "PYTHONIOENCODING"                = "utf-8"
    }
    Invoke-ProcessClean -Tag $Tag -FilePath $PythonExe -ArgumentList $PyArgs -ExtraEnv $pyEnv -TimeoutSec $TimeoutSec -UpdateChildPid
}

function Test-PauseForQueryRequested {
    if (-not $PauseOnActiveQuery) { return $false }
    return (Test-Path -LiteralPath $PauseForQueryFile)
}

function Get-PauseForQueryReason {
    if (-not (Test-Path -LiteralPath $PauseForQueryFile)) { return "" }
    try {
        $raw = [System.IO.File]::ReadAllText($PauseForQueryFile, [System.Text.UTF8Encoding]::new($false)).TrimStart([char]0xFEFF)
        $obj = $raw | ConvertFrom-Json
        if ($obj -and $obj.reason) { return [string]$obj.reason }
    } catch { }
    return "interactive_query"
}

function Resolve-NodeExecutable {
    $cmd = Get-Command node -ErrorAction SilentlyContinue
    if ($cmd -and $cmd.Source) { return $cmd.Source }
    $repoGuess = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
    $candidates = @()
    if ($env:OFLO_REPO_ROOT) { $candidates += (Join-Path $env:OFLO_REPO_ROOT "jstack.local.json") }
    if ($repoGuess) { $candidates += (Join-Path $repoGuess "jstack.local.json") }
    $candidates += (Join-Path $env:USERPROFILE "local-aide\jstack.local.json")
    foreach ($cfgCandidate in $candidates) {
        if (Test-Path -LiteralPath $cfgCandidate) {
            try {
                $j = Get-Content -LiteralPath $cfgCandidate -Raw -Encoding UTF8 | ConvertFrom-Json
                if ($j.node -and (Test-Path -LiteralPath ([string]$j.node))) { return [string]$j.node }
            } catch { }
        }
    }
    return $null
}

function Parse-LocalTimeMinutes {
    param([string]$Value)
    if ($Value -match '^\s*(\d{1,2}):(\d{2})\s*$') {
        $hh = [int]$Matches[1]
        $mm = [int]$Matches[2]
        if ($hh -ge 0 -and $hh -le 23 -and $mm -ge 0 -and $mm -le 59) {
            return ($hh * 60) + $mm
        }
    }
    return -1
}

function ConvertTo-ShortDayName {
    param([System.DayOfWeek]$DayOfWeek)
    switch ($DayOfWeek) {
        ([System.DayOfWeek]::Monday)    { return "Mon" }
        ([System.DayOfWeek]::Tuesday)   { return "Tue" }
        ([System.DayOfWeek]::Wednesday) { return "Wed" }
        ([System.DayOfWeek]::Thursday)  { return "Thu" }
        ([System.DayOfWeek]::Friday)    { return "Fri" }
        ([System.DayOfWeek]::Saturday)  { return "Sat" }
        ([System.DayOfWeek]::Sunday)    { return "Sun" }
    }
    return "Mon"
}

function Test-DayAllowed {
    param([string]$ShortDay, [string[]]$AllowedDays)
    if ($null -eq $AllowedDays -or $AllowedDays.Count -eq 0) { return $false }
    foreach ($d in $AllowedDays) {
        if ([string]::IsNullOrWhiteSpace($d)) { continue }
        $clean = $d.Trim()
        if ($clean.Length -ge 3 -and ($clean.Substring(0, 3) -ieq $ShortDay)) {
            return $true
        }
    }
    return $false
}

function Test-WithinTrainingWindow {
    param(
        [DateTime]$Now = (Get-Date),
        [bool]$Enabled = $ScheduleEnabled,
        [string]$StartLocal = $WindowStartLocal,
        [string]$EndLocal = $WindowEndLocal,
        [string[]]$Days = $WindowDays
    )
    if ($Force -or -not $Enabled) { return $true }
    $startMin = Parse-LocalTimeMinutes -Value $StartLocal
    $endMin   = Parse-LocalTimeMinutes -Value $EndLocal
    if ($startMin -lt 0 -or $endMin -lt 0) { return $true }

    $nowMin = ($Now.Hour * 60) + $Now.Minute
    $todayShort = ConvertTo-ShortDayName -DayOfWeek $Now.DayOfWeek
    $yesterdayShort = ConvertTo-ShortDayName -DayOfWeek ($Now.AddDays(-1).DayOfWeek)

    if ($startMin -eq $endMin) {
        return (Test-DayAllowed -ShortDay $todayShort -AllowedDays $Days)
    }
    if ($startMin -lt $endMin) {
        # Same-day window (e.g. 08:00 -> 12:00)
        if (-not (Test-DayAllowed -ShortDay $todayShort -AllowedDays $Days)) { return $false }
        return ($nowMin -ge $startMin -and $nowMin -lt $endMin)
    }
    # Overnight / midnight-wrapping window (e.g. 22:00 -> 06:00)
    if ($nowMin -ge $startMin) {
        return (Test-DayAllowed -ShortDay $todayShort -AllowedDays $Days)
    }
    if ($nowMin -lt $endMin) {
        return (Test-DayAllowed -ShortDay $yesterdayShort -AllowedDays $Days)
    }
    return $false
}

function Test-OutsideTrainingWindow {
    param([DateTime]$Now = (Get-Date))
    return -not (Test-WithinTrainingWindow -Now $Now)
}

function Get-WindowEndEpoch {
    param(
        [DateTime]$Now = (Get-Date),
        [bool]$Enabled = $ScheduleEnabled,
        [string]$StartLocal = $WindowStartLocal,
        [string]$EndLocal = $WindowEndLocal
    )
    if ($Force -or -not $Enabled) { return [int64]0 }
    $startMin = Parse-LocalTimeMinutes -Value $StartLocal
    $endMin   = Parse-LocalTimeMinutes -Value $EndLocal
    if ($startMin -lt 0 -or $endMin -lt 0 -or $startMin -eq $endMin) { return [int64]0 }
    $endHour = [int][Math]::Floor($endMin / 60)
    $endMinute = $endMin % 60
    $endDt = [DateTime]::new($Now.Year, $Now.Month, $Now.Day, $endHour, $endMinute, 0, $Now.Kind)
    if ($startMin -gt $endMin) {
        # Midnight-wrapping window: if now is >= start, end is tomorrow
        $nowMin = ($Now.Hour * 60) + $Now.Minute
        if ($nowMin -ge $startMin) {
            $endDt = $endDt.AddDays(1)
        }
    } elseif ($endDt -le $Now) {
        return [int64]0
    }
    $dto = [DateTimeOffset]::new($endDt)
    return [int64]$dto.ToUnixTimeSeconds()
}

$script:OllamaWasRunning = $false

function Resolve-OfloMcpExecutable {
    $candidates = @()
    if ($env:OFLO_MCP_BIN) { $candidates += $env:OFLO_MCP_BIN }
    $repoGuess = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
    if ($env:OFLO_REPO_ROOT) { $candidates += (Join-Path $env:OFLO_REPO_ROOT "rust\bin\oflo-mcp.exe") }
    if ($repoGuess) { $candidates += (Join-Path $repoGuess "rust\bin\oflo-mcp.exe") }
    $candidates += (Join-Path $env:USERPROFILE "local-aide\bin\oflo-mcp.exe")
    foreach ($c in $candidates) {
        if ($c -and (Test-Path -LiteralPath $c)) { return $c }
    }
    $cmd = Get-Command oflo-mcp.exe -ErrorAction SilentlyContinue
    if ($cmd -and $cmd.Source) { return $cmd.Source }
    return $null
}

function Stop-NativeEngineForTraining {
    $mcp = Resolve-OfloMcpExecutable
    if ($mcp) {
        Write-Log "Draining oflo-engine + jstack-router via oflo-mcp.exe stop-engine..."
        try {
            & $mcp stop-engine | ForEach-Object { Write-Log "[stop-engine] $_" }
            return
        } catch { Write-Log "WARN: oflo-mcp stop-engine failed: $($_.Exception.Message)" }
    }
    if (Test-Path -LiteralPath $SwitchEngineScript) {
        Write-Log "Draining native engine via switch-engine.mjs --drain-for-lora..."
        try {
            $nodeExe = Resolve-NodeExecutable
            if ($nodeExe) { & $nodeExe $SwitchEngineScript --drain-for-lora | ForEach-Object { Write-Log "[switch-engine] $_" } }
        } catch { Write-Log "WARN: switch-engine drain failed: $($_.Exception.Message)" }
    }
}

function Stop-OllamaForTraining {
    if ($DryRun) { return }
    [void](Write-DiskWarningIfLow)
    $engineMode = Get-EngineMode
    if ($engineMode -eq "oflo-engine" -or $engineMode -eq "llama-server" -or $engineMode -eq "canary") {
        Stop-NativeEngineForTraining
    }
    # Never spawn `ollama stop` via piped child process (auto-starts daemon and deadlocks pipes).
    $ollamaProcs = Get-Process -Name "ollama" -ErrorAction SilentlyContinue
    if ($ollamaProcs) {
        $script:OllamaWasRunning = $true
        try {
            $psResp = Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/ps" -Method Get -TimeoutSec 5 -ErrorAction Stop
            if ($psResp -and $psResp.models) {
                foreach ($m in $psResp.models) {
                    $mName = [string]$m.name
                    if (-not [string]::IsNullOrWhiteSpace($mName)) {
                        Write-Log "Unloading Ollama model '$mName' via HTTP API (keep_alive=0)..."
                        $unloadBody = @{ model = $mName; keep_alive = 0 } | ConvertTo-Json -Compress
                        try {
                            [void](Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/generate" -Method Post -ContentType "application/json" -Body $unloadBody -TimeoutSec 5 -ErrorAction SilentlyContinue)
                        } catch { }
                    }
                }
            }
        } catch {
            Write-Log "WARN: Ollama HTTP /api/ps unload probe skipped: $($_.Exception.Message)"
        }
        Stop-Process -Name "ollama", "ollama app" -Force -ErrorAction SilentlyContinue
        Start-Sleep -Seconds 1
    }
    foreach ($procName in @("ollama app", "ollama", "llama-server", "oflo-engine", "oflo-rpc", "oflo-verifyd", "jstack-router", "ollama_llama_server")) {
        $procs = Get-Process -Name $procName -ErrorAction SilentlyContinue
        if ($procs) {
            Write-Log "Pausing $procName ($($procs.Count) proc) to protect GPU VRAM and host RAM during training..."
            $procs | Stop-Process -Force -ErrorAction SilentlyContinue
        }
    }
    Start-Sleep -Seconds 2
    [void](Wait-ForGpuVramFree -MinFreeMiB 18000 -MaxChecks 10 -IntervalSec 2 -ThrowOnTimeout)
}

function Ensure-OllamaRunning {
    if ($DryRun) { return $true }
    try {
        [void](Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -Method Get -TimeoutSec 4 -ErrorAction Stop)
        return $true
    } catch { }

    Write-Log "Ollama recovery: starting Ollama daemon..."
    # Ensure Machine + User OLLAMA_* env vars are set in current process so child inherits them
    foreach ($scope in @("Machine", "User")) {
        foreach ($entry in [Environment]::GetEnvironmentVariables($scope).GetEnumerator()) {
            if ($entry.Key -like "OLLAMA*") {
                [Environment]::SetEnvironmentVariable($entry.Key, $entry.Value, "Process")
            }
        }
    }

    $ollamaExe = $null
    $ollamaCmd = Get-Command ollama -ErrorAction SilentlyContinue
    if ($ollamaCmd) { $ollamaExe = $ollamaCmd.Source }
    if (-not $ollamaExe) {
        $candExe = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe"
        if (Test-Path $candExe) { $ollamaExe = $candExe }
    }
    if (-not $ollamaExe) {
        Write-Log "Ollama recovery warning: ollama.exe executable not found."
        return $false
    }

    $launched = $false
    try {
        # Detached via WMI Win32_Process.Create so it works identically in interactive, SSH, and Task Scheduler sessions
        $startup = New-CimInstance -ClassName Win32_ProcessStartup -Property @{ ShowWindow = [uint16]0 } -ClientOnly
        $wmiRes = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
            CommandLine               = "`"$ollamaExe`" serve"
            ProcessStartupInformation = $startup
        }
        if ($wmiRes -and $wmiRes.ReturnValue -eq 0) {
            Write-Log "Ollama recovery: launched detached ollama.exe serve (PID=$($wmiRes.ProcessId))."
            $launched = $true
        }
    } catch {
        Write-Log "Ollama recovery WMI fallback: $($_.Exception.Message)"
    }
    if (-not $launched) {
        Start-Process -FilePath $ollamaExe -ArgumentList @("serve") -WindowStyle Hidden
    }

    for ($i = 0; $i -lt 20; $i++) {
        Start-Sleep -Seconds 1
        try {
            [void](Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -Method Get -TimeoutSec 3 -ErrorAction Stop)
            Write-Log "Ollama recovery: API is back online."
            return $true
        } catch { }
    }
    Write-Log "Ollama recovery warning: timed out waiting for http://127.0.0.1:11434/api/tags"
    return $false
}

function Stop-EvalOllama {
    if ($null -ne $script:EvalOllamaProc) {
        try { if (-not $script:EvalOllamaProc.HasExited) { & taskkill /F /T /PID $script:EvalOllamaProc.Id 2>$null | Out-Null } } catch { }
        try { $script:EvalOllamaProc.Dispose() } catch { }
        $script:EvalOllamaProc = $null
    }
}

function Start-EvalOllama {
    if ($DryRun) { return $true }
    Stop-EvalOllama
    $exe = (Get-Command ollama -ErrorAction SilentlyContinue).Source
    if (-not $exe) { $cand = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe"; if (Test-Path -LiteralPath $cand) { $exe = $cand } }
    if (-not $exe) { throw "Eval Ollama binary not found." }
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $exe; $psi.Arguments = "serve"; $psi.UseShellExecute = $false; $psi.CreateNoWindow = $true
    foreach ($scope in @("Machine", "User")) {
        foreach ($entry in [Environment]::GetEnvironmentVariables($scope).GetEnumerator()) {
            if ($entry.Key -like "OLLAMA*") { $psi.EnvironmentVariables[$entry.Key] = [string]$entry.Value }
        }
    }
    $psi.EnvironmentVariables["OLLAMA_HOST"] = "127.0.0.1:$EvalOllamaPort"
    $proc = [System.Diagnostics.Process]::Start($psi)
    $script:EvalOllamaProc = $proc
    for ($i = 0; $i -lt 30; $i++) {
        Start-Sleep -Seconds 1
        try {
            $ver = [string](Invoke-RestMethod -Uri "$EvalOllamaUrl/api/version" -TimeoutSec 2 -ErrorAction Stop).version
            if ($ver -match "llama-router") { throw "Port $EvalOllamaPort returned llama-router ($ver)!" }
            if ($ver) { Write-Log "Isolated eval Ollama ready on $EvalOllamaUrl (PID=$($proc.Id), version=$ver)"; return $true }
        } catch { }
    }
    Stop-EvalOllama; throw "Timed out waiting for isolated native Ollama on $EvalOllamaUrl"
}

function Invoke-OllamaRecovery {
    if ($DryRun) { return $true }
    try {
        if (-not (Ensure-OllamaRunning)) { return $false }
        $tagsResp = Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -Method Get -TimeoutSec 10 -ErrorAction Stop
        $tagNames = @()
        if ($tagsResp -and $tagsResp.models) {
            $tagNames = @($tagsResp.models | ForEach-Object { $_.name })
        }
        Write-Log "Ollama recovery: API reachable ($($tagNames.Count) tags)."
        Write-Log "Ollama recovery: warming $OllamaLiveTag (1-token keep_alive)..."
        $body = @{
            model      = $OllamaLiveTag
            prompt     = "ok"
            stream     = $false
            keep_alive = "30m"
            options    = @{
                num_predict = 1
                temperature = 0
            }
        } | ConvertTo-Json -Depth 4
        $warm = Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/generate" -Method Post -ContentType "application/json" -Body $body -TimeoutSec 180 -ErrorAction Stop
        Write-Log "Ollama recovery: warmed $OllamaLiveTag (done=$($warm.done))."
        return $true
    } catch {
        Write-Log "Ollama recovery warning: $($_.Exception.Message)"
        return $false
    }
}

function Invoke-EngineRecovery {
    if ($DryRun) { $script:RecoveryAction = "skipped_dry_run"; return $true }
    Stop-EvalOllama
    $mode = Get-EngineMode
    $maxAttempts = 3
    for ($attempt = 1; $attempt -le $maxAttempts; $attempt++) {
        if ($mode -eq "oflo-engine" -or $mode -eq "llama-server" -or $mode -eq "canary") {
            try {
                $mcp = Resolve-OfloMcpExecutable
                if ($mcp) {
                    Write-Log "Engine recovery (attempt $attempt/$maxAttempts): reconciling oflo-engine + jstack-router via oflo-mcp.exe start-engine..."
                    & $mcp start-engine | ForEach-Object { Write-Log "[start-engine] $_" }
                } elseif (Test-Path -LiteralPath $SwitchEngineScript) {
                    $nodeExe = Resolve-NodeExecutable
                    if (-not $nodeExe) { throw "Neither oflo-mcp.exe nor node.exe was found for engine recovery." }
                    Write-Log "Engine recovery (attempt $attempt/$maxAttempts): reconciling native engine + jstack-router via switch-engine.mjs --ensure..."
                    & $nodeExe $SwitchEngineScript --ensure | ForEach-Object { Write-Log "[switch-engine] $_" }
                } else {
                    throw "oflo-mcp.exe and switch-engine.mjs are both unavailable for engine recovery."
                }
                $eh = Invoke-RestMethod -Uri "http://127.0.0.1:11436/health" -TimeoutSec 5 -ErrorAction Stop
                $rh = Invoke-RestMethod -Uri "http://127.0.0.1:11434/router/health" -TimeoutSec 5 -ErrorAction Stop
                $rv = [string](Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/version" -TimeoutSec 5 -ErrorAction Stop).version
                $tags = Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 5 -ErrorAction Stop
                $firstTag = if ($tags -and $tags.models) { $tags.models | Select-Object -First 1 } else { $null }
                $tagDigest = if ($firstTag -and $firstTag.digest) { [string]$firstTag.digest } else { "" }
                $activeDigest = ""
                if (Test-Path -LiteralPath $ActiveModelFile) {
                    try {
                        $amObj = Get-Content -LiteralPath $ActiveModelFile -Raw -Encoding UTF8 | ConvertFrom-Json
                        if ($amObj -and $amObj.digest) {
                            $activeDigest = ([string]$amObj.digest) -replace '^sha256:', ''
                        }
                    } catch { }
                }
                Write-Log "Engine recovery verified: engine=$($eh.status) routerOk=$($rh.ok) version=$rv tagDigestMatch=$($activeDigest -and ($tagDigest -replace '^sha256:','') -eq $activeDigest)"
                $script:RecoveryAction = "engine_restored_oflo_engine_attempt_$attempt"
                return $true
            } catch {
                Write-Log "ERROR: Engine recovery (oflo-engine attempt $attempt/$maxAttempts) failed: $($_.Exception.Message)"
                if ($attempt -lt $maxAttempts) { Start-Sleep -Seconds ($attempt * 2) }
            }
        } else {
            Write-Log "Engine recovery (attempt $attempt/$maxAttempts): restoring Ollama..."
            if (Invoke-OllamaRecovery) {
                $script:RecoveryAction = "engine_restored_ollama_attempt_$attempt"
                return $true
            }
            if ($attempt -lt $maxAttempts) { Start-Sleep -Seconds ($attempt * 2) }
        }
    }
    $script:RecoveryAction = "engine_recovery_failed_after_${maxAttempts}_attempts"
    return $false
}

function Test-AndReapStaleRunLock {
    param([int]$StaleHeartbeatMinutes = 20)
    if (-not (Test-Path -LiteralPath $RunLockFile)) { return $true }
    try {
        $rawLock = Get-Content -LiteralPath $RunLockFile -Raw -Encoding UTF8
        if ([string]::IsNullOrWhiteSpace($rawLock)) {
            Write-Log "Reaping empty stale run-lock.json..."
            Remove-Item -LiteralPath $RunLockFile -Force -ErrorAction SilentlyContinue
            return $true
        }
        $lk = $rawLock | ConvertFrom-Json
        $lkPid = if ($null -ne $lk -and $null -ne $lk.pid) { [int]$lk.pid } else { 0 }
        if ($lkPid -gt 0 -and $lkPid -ne $PID) {
            $lp = Get-Process -Id $lkPid -ErrorAction SilentlyContinue
            if ($null -eq $lp) {
                Write-Log "Reaping stale run-lock.json (dead PID $lkPid)."
                Remove-Item -LiteralPath $RunLockFile -Force -ErrorAction SilentlyContinue
                return $true
            }
            $sameProcess = $true
            if ($lk.startUtc) {
                try {
                    $sameProcess = ($lp.StartTime.ToUniversalTime().ToString("o") -eq [string]$lk.startUtc)
                } catch {
                    $sameProcess = $true
                }
            }
            if (-not $sameProcess) {
                Write-Log "Reaping stale run-lock.json (PID $lkPid recycled; startUtc mismatch)."
                Remove-Item -LiteralPath $RunLockFile -Force -ErrorAction SilentlyContinue
                return $true
            }
            $hbRaw = if ($lk.PSObject.Properties['lastHeartbeatUtc'] -and $lk.lastHeartbeatUtc) { [string]$lk.lastHeartbeatUtc } elseif ($lk.startedUtc) { [string]$lk.startedUtc } else { "" }
            if ($hbRaw) {
                try {
                    $hbDt = [DateTimeOffset]::Parse($hbRaw).UtcDateTime
                    $ageMin = ([DateTime]::UtcNow - $hbDt).TotalMinutes
                    if ($ageMin -gt $StaleHeartbeatMinutes) {
                        Write-Log ("Reaping stale run-lock.json (PID {0} heartbeat {1:N1}m old > {2}m threshold)." -f $lkPid, $ageMin, $StaleHeartbeatMinutes)
                        Remove-Item -LiteralPath $RunLockFile -Force -ErrorAction SilentlyContinue
                        return $true
                    }
                } catch { }
            }
            Write-Log "Another training run owns run-lock.json (PID $lkPid). Exiting."
            return $false
        }
        if ($lkPid -le 0) {
            Write-Log "Reaping malformed run-lock.json (invalid PID=$lkPid)."
            Remove-Item -LiteralPath $RunLockFile -Force -ErrorAction SilentlyContinue
        }
    } catch {
        Write-Log "Reaping unreadable/corrupt run-lock.json: $($_.Exception.Message)"
        Remove-Item -LiteralPath $RunLockFile -Force -ErrorAction SilentlyContinue
    }
    return $true
}

function Release-RunLock {
    if ($script:OwnsRunLock -and (Test-Path -LiteralPath $RunLockFile)) {
        $shouldRemove = $true
        try {
            $lk = Get-Content -LiteralPath $RunLockFile -Raw -Encoding UTF8 | ConvertFrom-Json
            if ($null -ne $lk -and $null -ne $lk.pid) {
                $lkPid = [int]$lk.pid
                if ($lkPid -gt 0 -and $lkPid -ne $PID) {
                    $otherProc = Get-Process -Id $lkPid -ErrorAction SilentlyContinue
                    if ($null -ne $otherProc) { $shouldRemove = $false }
                }
            }
        } catch {
            $shouldRemove = $true
        }
        if ($shouldRemove) {
            Remove-Item -LiteralPath $RunLockFile -Force -ErrorAction SilentlyContinue
        }
        $script:OwnsRunLock = $false
    }
}

# Startup PID-verified stale lock reaper before acquiring ownership
if (-not (Test-AndReapStaleRunLock)) {
    exit 0
}

$prev = Read-TrainingStatus
$lastResult    = if ($prev -and $prev.lastResult) { [string]$prev.lastResult } else { "" }
$lastScore     = if ($prev -and $null -ne $prev.lastScore) { $prev.lastScore } else { $null }
$baselineScore = if ($prev -and $null -ne $prev.baselineScore) { $prev.baselineScore } else { $null }
$activeVersion = if ($prev -and $prev.activeVersion) { [string]$prev.activeVersion } else { "base" }

if ($prev -and ($prev.state -in @("running", "evaluating")) -and $prev.pid -and ([int]$prev.pid -ne $PID)) {
    if (Get-Process -Id ([int]$prev.pid) -ErrorAction SilentlyContinue) {
        Write-Log "Another training run is already active (PID $($prev.pid), stage=$($prev.stage)). Exiting."
        exit 0
    } else {
        Write-Log "Detected stale training-status.json from dead PID $($prev.pid) (state=$($prev.state)); recovering cleanly."
    }
}

try {
    $myStart = (Get-Process -Id $PID).StartTime.ToUniversalTime().ToString("o")
    $nowHb = [DateTime]::UtcNow.ToString("o")
    $lkObj = [ordered]@{ pid = $PID; startUtc = $myStart; startedUtc = $StartedUtc; lastHeartbeatUtc = $nowHb }
    [System.IO.File]::WriteAllText("$RunLockFile.tmp.$PID", ($lkObj | ConvertTo-Json -Compress), [System.Text.UTF8Encoding]::new($false))
    Move-Item -LiteralPath "$RunLockFile.tmp.$PID" -Destination $RunLockFile -Force
    $script:OwnsRunLock = $true
    $script:LastHeartbeatWrite = [DateTime]::UtcNow
} catch { }
Enable-SystemWakeLock

$IsContinuousMode = Test-ContinuousEnabled
if ($Continuous -and -not (Test-Path -LiteralPath $StopFlagFile)) {
    Set-ContinuousModeState $true
    $IsContinuousMode = $true
}

$currentStage = "init"
$finalWritten = $false
$finalState   = ""
$exitCode     = 0
$didRunContinuous = $false

function Update-ContinuousMetricsAfterEval([bool]$Promoted, $NewTestingLoss, [int]$DeltaPromoted) {
    if (-not (Test-Path -LiteralPath $ContinuousMetricsFile)) { return }
    try {
        $cm = Get-Content -LiteralPath $ContinuousMetricsFile -Raw -Encoding UTF8 | ConvertFrom-Json
        $patch = @{ improvedSincePromote = 0; worseStreak = 0 }
        if ($Promoted) {
            if ($null -ne $NewTestingLoss) {
                $patch["liveTestingLoss"] = [double]$NewTestingLoss
                $patch["bestTestingLoss"] = [double]$NewTestingLoss
            }
            $patch["fit"] = $null
            $patch["consecutiveRejections"] = 0
            $patch["promotedCount"] = ([int]$cm.promotedCount) + $DeltaPromoted
        } else {
            if ($null -ne $cm.liveTestingLoss) { $patch["bestTestingLoss"] = [double]$cm.liveTestingLoss }
            if ($null -ne $cm.liveTaskLosses) { $patch["bestTaskLosses"] = $cm.liveTaskLosses }
            # Preserve FitController window across rejections; mark reload so trainer skips jump penalty cleanly
            $patch["pendingReloadRestored"] = $true
        }
        [void](Invoke-StatusWriterPatch -TargetFile $ContinuousMetricsFile -Fields $patch -NoTimestamp)
    } catch { }
}

try {
    if (Test-OutsideTrainingWindow) {
        $msg = "Skipped: outside configured training schedule window ($WindowStartLocal-$WindowEndLocal local, days=$($WindowDays -join ',')) (use -Force to override)"
        Write-Log $msg
        Update-TrainingStatus -Fields @{
            state         = "idle"
            stage         = "outside_schedule_window"
            stageDetail   = $msg
            startedUtc    = $StartedUtc
            lastResult    = $msg
            lastScore     = $lastScore
            activeVersion = $activeVersion
            pid           = 0
            childPid      = 0
        } -IncludeLogTail
        $finalWritten = $true
        $exitCode = 0
    } elseif (-not (Test-Path -LiteralPath $PythonExe -PathType Leaf) -or -not (Test-PythonHasTorch $PythonExe)) {
        $setupScript = Find-SetupVenvScript -BaseTrainingDir $BaseDir
        $bootstrapped = $false
        if ($setupScript -and -not $DryRun) {
            Write-Log "Training Python venv missing or incomplete at $PythonExe; auto-provisioning via $setupScript ..."
            Update-TrainingStatus -Fields @{
                state         = "running"
                stage         = "provisioning_venv"
                stageDetail   = "Provisioning Python CUDA training .venv (one-time setup)..."
                startedUtc    = $StartedUtc
                activeVersion = $activeVersion
                pid           = $PID
                childPid      = 0
            } -IncludeLogTail
            try {
                # Use System.Diagnostics.Process (not PowerShell 5.1 2>&1 under ErrorActionPreference=Stop)
                # so pip warnings, CLIXML progress, or Write-Warning on stderr never abort setup-venv.ps1!
                $venvTarget = Join-Path $BaseDir ".venv"
                $psi = New-Object System.Diagnostics.ProcessStartInfo
                $psi.FileName = "powershell.exe"
                $psi.Arguments = "-NoProfile -NonInteractive -ExecutionPolicy Bypass -File `"$setupScript`" -VenvDir `"$venvTarget`""
                $psi.WorkingDirectory = $BaseDir
                $psi.UseShellExecute = $false
                $psi.CreateNoWindow = $true
                $psi.RedirectStandardOutput = $true
                $psi.RedirectStandardError = $true
                $proc = New-Object System.Diagnostics.Process
                $proc.StartInfo = $psi
                $outSb = New-Object System.Text.StringBuilder
                $errSb = New-Object System.Text.StringBuilder
                $outHandler = [System.Diagnostics.DataReceivedEventHandler]{ param($s, $e) if ($e.Data) { [void]$outSb.AppendLine($e.Data) } }
                $errHandler = [System.Diagnostics.DataReceivedEventHandler]{ param($s, $e) if ($e.Data) { [void]$errSb.AppendLine($e.Data) } }
                $proc.add_OutputDataReceived($outHandler)
                $proc.add_ErrorDataReceived($errHandler)
                [void]$proc.Start()
                $proc.BeginOutputReadLine()
                $proc.BeginErrorReadLine()
                # Wait up to 25 minutes for one-time CUDA PyTorch download + wheel install.
                $finished = $proc.WaitForExit(1500000)
                if (-not $finished) {
                    try { $proc.Kill() } catch {}
                    throw "setup-venv.ps1 timed out after 25 minutes"
                }
                $proc.WaitForExit()
                foreach ($line in ($outSb.ToString() -split "`r?`n")) {
                    if ($line.Trim()) { Write-Log "[setup-venv] $line" }
                }
                foreach ($line in ($errSb.ToString() -split "`r?`n")) {
                    if ($line.Trim() -and $line -notmatch '^#< CLIXML') { Write-Log "[setup-venv:stderr] $line" }
                }
                $setupRc = $proc.ExitCode
                $proc.Dispose()
                if ($setupRc -eq 0) {
                    $PythonExe = Resolve-TrainingPythonExe -ConfiguredPath (Join-Path $BaseDir ".venv\Scripts\python.exe") -BaseTrainingDir $BaseDir
                    if ((Test-Path -LiteralPath $PythonExe -PathType Leaf) -and (Test-PythonHasTorch $PythonExe)) {
                        $bootstrapped = $true
                        Write-Log "Auto-provisioned CUDA training Python venv successfully at $PythonExe"
                    }
                } else {
                    Write-Log "WARNING: setup-venv.ps1 exited with code $setupRc"
                }
            } catch {
                Write-Log "WARNING: Auto-provision via setup-venv.ps1 failed: $($_.Exception.Message)"
            }
        }
        if (-not $bootstrapped) {
            $hintScript = if ($setupScript) { $setupScript } else { Join-Path $BaseDir "setup-venv.ps1" }
            $errMsg = "Python venv not found at $PythonExe (run $hintScript first)"
            Write-Log "ERROR: $errMsg"
            Disable-PersistedContinuousOnFailure -Reason "python_venv_not_found"
            Update-TrainingStatus -Fields @{
                state         = "failed"
                stage         = "init"
                stageDetail   = $errMsg
                startedUtc    = $StartedUtc
                lastResult    = $errMsg
                lastScore     = $lastScore
                activeVersion = $activeVersion
                pid           = 0
                childPid      = 0
            } -IncludeLogTail
            $finalWritten = $true
            $exitCode = 1
        }
    }
    if (-not $finalWritten -and -not (Test-Path -LiteralPath $PythonExe -PathType Leaf)) {
        $exitCode = 1
    } elseif ($finalWritten) {
        # Handled above (outside schedule window or missing Python venv)
    } elseif ($IsClusterTraining -and -not ($IsContinuousMode -and -not $DryRun -and ([string]::IsNullOrWhiteSpace($EffectiveClusterRole) -or $EffectiveClusterRole -ieq "server"))) {
        $tmpNodesFile = ""
        try {
            $ClusterTrainerScript = Join-Path $ScriptsDir "cluster_trainer.py"
            if (-not (Test-Path -LiteralPath $ClusterTrainerScript)) {
                $altBaseCluster = Join-Path $BaseDir "cluster_trainer.py"
                if (Test-Path -LiteralPath $altBaseCluster) {
                    $ClusterTrainerScript = $altBaseCluster
                } elseif ($PSScriptRoot) {
                    $altPssCluster = Join-Path $PSScriptRoot "cluster_trainer.py"
                    if (Test-Path -LiteralPath $altPssCluster) {
                        $ClusterTrainerScript = $altPssCluster
                    }
                }
            }
            if (-not (Test-Path -LiteralPath $ClusterTrainerScript)) {
                throw "cluster_trainer.py not found in $ScriptsDir or $BaseDir"
            }

            $clusterCliRole = if ($EffectiveClusterRole -ieq "server") { "server" } else { "worker" }
            $clusterSyncCanonical = if ($EffectiveSyncStrategy -ieq "SyncDdpGloo") { "syncDdpGloo" } else { "diLoCo" }
            $clusterNetCanonical = if ($EffectiveClusterNetMode -ieq "Ethernet") { "ethernet" } else { "lan" }

            Write-Log "Starting Oflo CLUSTER multi-GPU training (role=$clusterCliRole, strategy=$clusterSyncCanonical, syncEverySteps=$EffectiveSyncEverySteps, networkMode=$clusterNetCanonical, model=$OllamaLiveTag, PID=$PID, DryRun=$DryRun)"
            $currentStage = "cluster_train"
            Update-TrainingStatus -Fields @{
                state                   = "running"
                stage                   = "cluster_train"
                stageIndex              = 1
                stageTotal              = 5
                stageDetail             = "Coordinating multi-GPU cluster training ($clusterSyncCanonical, role=$clusterCliRole, net=$clusterNetCanonical)..."
                method                  = $TrainingMethod
                datasets                = @($SelectedDatasetIds)
                baseModelTag            = $BaseModelTag
                baseModelDigest         = $BaseModelDigest
                cluster_training_active = $true
                clusterTrainingActive   = $true
                sync_strategy           = $clusterSyncCanonical
                syncStrategy            = $clusterSyncCanonical
                clusterRole             = $clusterCliRole
                clusterNetworkMode      = $clusterNetCanonical
                startedUtc              = $StartedUtc
                pid                     = $PID
                childPid                = 0
            } -IncludeLogTail

            if (-not $DryRun) {
                $currentStage = "freeing_vram"
                Stop-OllamaForTraining
            }

            $currentStage = "cluster_train"
            $bindHostEnv = if (-not [string]::IsNullOrWhiteSpace($env:OFLO_CLUSTER_BIND_HOST)) { $env:OFLO_CLUSTER_BIND_HOST.Trim() } else { "0.0.0.0" }
            $bindPortEnv = if (-not [string]::IsNullOrWhiteSpace($env:OFLO_CLUSTER_COORD_PORT)) { $env:OFLO_CLUSTER_COORD_PORT.Trim() } else { "11438" }
            if ([string]::IsNullOrWhiteSpace($EffectiveCoordinatorUrl) -and -not [string]::IsNullOrWhiteSpace($env:OFLO_CLUSTER_COORDINATOR_URL)) {
                $EffectiveCoordinatorUrl = $env:OFLO_CLUSTER_COORDINATOR_URL.Trim()
            }
            if ([string]::IsNullOrWhiteSpace($EffectiveCoordinatorUrl) -and -not [string]::IsNullOrWhiteSpace($env:OFLO_CLUSTER_URL)) {
                $EffectiveCoordinatorUrl = $env:OFLO_CLUSTER_URL.Trim()
            }
            if ([string]::IsNullOrWhiteSpace($EffectiveCoordinatorUrl)) {
                $EffectiveCoordinatorUrl = "http://127.0.0.1:11438"
            }
            if (-not $DryRun -and $clusterCliRole -eq "worker") {
                # Canonical v2.5 worker launcher (never routes to deleted legacy cluster_trainer HTTP server)
                $WorkerScriptName = if ($ParallelismMode -ieq "pipeline_model_parallel") { "pipeline_parallel_runner.py" } else { "cluster_worker_runner.py" }
                $WorkerRunnerScript = Join-Path $ScriptsDir $WorkerScriptName
                if (-not (Test-Path -LiteralPath $WorkerRunnerScript)) {
                    $altBaseWorker = Join-Path $BaseDir $WorkerScriptName
                    if (Test-Path -LiteralPath $altBaseWorker) {
                        $WorkerRunnerScript = $altBaseWorker
                    } elseif ($PSScriptRoot) {
                        $altPssWorker = Join-Path $PSScriptRoot $WorkerScriptName
                        if (Test-Path -LiteralPath $altPssWorker) { $WorkerRunnerScript = $altPssWorker }
                    }
                }
                if (-not (Test-Path -LiteralPath $WorkerRunnerScript)) {
                    throw "$WorkerScriptName not found in $ScriptsDir or $BaseDir"
                }
                $clusterArgs = @(
                    $WorkerRunnerScript,
                    "--config", $ConfigPath,
                    "--coordinator-url", $EffectiveCoordinatorUrl,
                    "--sync-every-steps", "$EffectiveSyncEverySteps"
                )
                if ($MaxRounds -gt 0) { $clusterArgs += @("--max-rounds", "$MaxRounds") }
                if (-not [string]::IsNullOrWhiteSpace($TrainingSessionId)) { $clusterArgs += @("--session-id", $TrainingSessionId) }
            } else {
                $clusterArgs = @(
                    $ClusterTrainerScript,
                    "--config", $ConfigPath,
                    "--role", $clusterCliRole,
                    "--sync-strategy", $clusterSyncCanonical,
                    "--sync-every-steps", "$EffectiveSyncEverySteps",
                    "--network-mode", $clusterNetCanonical,
                    "--bind-host", $bindHostEnv,
                    "--bind-port", $bindPortEnv,
                    "--status-file", $StatusPath
                )
                if ($MaxSteps -gt 0) { $clusterArgs += @("--max-steps", "$MaxSteps") }
                if ($MaxRounds -gt 0) { $clusterArgs += @("--rounds", "$MaxRounds") }
                if (-not [string]::IsNullOrWhiteSpace($EffectiveCoordinatorUrl)) {
                    $clusterArgs += @("--coordinator-url", $EffectiveCoordinatorUrl)
                }
                if (-not [string]::IsNullOrWhiteSpace($EffectiveClusterNodes)) {
                    $trimmedNodes = $EffectiveClusterNodes.Trim()
                    if ($trimmedNodes.StartsWith("@") -or (Test-Path -LiteralPath $trimmedNodes)) {
                        $clusterArgs += @("--nodes-json", $trimmedNodes)
                    } else {
                        $tmpNodesFile = Join-Path $StateDir ("cluster-nodes.$PID." + [Guid]::NewGuid().ToString("N") + ".json")
                        [System.IO.File]::WriteAllText($tmpNodesFile, $trimmedNodes, [System.Text.UTF8Encoding]::new($false))
                        $clusterArgs += @("--nodes-json", "@$tmpNodesFile")
                    }
                }
                if ($DryRun) { $clusterArgs += "--dry-run" }
            }

            $clusterPyEnv = @{
                "OFLO_TRAINING_DIR"               = $BaseDir
                "OFLO_CLUSTER_COORDINATOR_URL"    = $EffectiveCoordinatorUrl
                "HF_HOME"                         = $HfHome
                "HUGGINGFACE_HUB_CACHE"           = (Join-Path $HfHome "hub")
                "HF_DATASETS_CACHE"               = (Join-Path $HfHome "datasets")
                "HF_HUB_DISABLE_SYMLINKS_WARNING" = "1"
                "HF_HUB_DISABLE_TELEMETRY"        = "1"
                "HF_HUB_DOWNLOAD_TIMEOUT"         = "25"
                "HF_HUB_ETAG_TIMEOUT"             = "10"
                "TOKENIZERS_PARALLELISM"          = "false"
                "TQDM_ASCII"                      = " 123456789#"
                "PYTORCH_CUDA_ALLOC_CONF"         = "max_split_size_mb:128,garbage_collection_threshold:0.8"
                "UNSLOTH_GC_PINNED_MAX_GB"        = $(if ($cfg -and $null -ne $cfg.gc_pinned_max_gb) { "$($cfg.gc_pinned_max_gb)" } else { "4" })
                "PYTHONUNBUFFERED"                = "1"
                "PYTHONUTF8"                      = "1"
                "PYTHONIOENCODING"                = "utf-8"
            }
            $resolvedClusterTok = ""
            if (-not [string]::IsNullOrWhiteSpace($env:OFLO_CLUSTER_TOKEN)) {
                $resolvedClusterTok = $env:OFLO_CLUSTER_TOKEN.Trim()
            } else {
                $userHome = if (-not [string]::IsNullOrWhiteSpace($env:USERPROFILE)) { $env:USERPROFILE } else { [Environment]::GetFolderPath("UserProfile") }
                $tokCandidates = @(
                    (Join-Path $StateDir "cluster-token.txt"),
                    (Join-Path $userHome "local-aide\state\cluster\gateway-token.txt"),
                    (Join-Path $userHome "local-aide\state\gateway-token.txt")
                )
                foreach ($candTok in $tokCandidates) {
                    if ($candTok -and (Test-Path -LiteralPath $candTok)) {
                        try {
                            $tokText = (Get-Content -LiteralPath $candTok -Raw -Encoding UTF8 -ErrorAction Stop).Trim()
                            if (-not [string]::IsNullOrWhiteSpace($tokText)) {
                                $resolvedClusterTok = $tokText
                                break
                            }
                        } catch { }
                    }
                }
            }
            if (-not [string]::IsNullOrWhiteSpace($resolvedClusterTok)) {
                $clusterPyEnv["OFLO_CLUSTER_TOKEN"] = $resolvedClusterTok
            }

            Invoke-ProcessClean -Tag "cluster_trainer" -FilePath $PythonExe -ArgumentList $clusterArgs -ExtraEnv $clusterPyEnv -TimeoutSec 28800 -IgnoreExitCode -UpdateChildPid
            $clusterRc = [int]$script:LastChildExitCode
            if ($tmpNodesFile -and (Test-Path -LiteralPath $tmpNodesFile)) {
                Remove-Item -LiteralPath $tmpNodesFile -Force -ErrorAction SilentlyContinue
                $tmpNodesFile = ""
            }
            if ($clusterRc -ne 0) {
                $detail = if ($script:LastChildErrorLine) { ": $($script:LastChildErrorLine)" } else { "" }
                throw "cluster_trainer failed (exit $clusterRc)$detail"
            }

            $finalState = if ($DryRun) { "idle" } else { "done" }
            $finalMsg = if ($DryRun) { "Cluster dry-run completed successfully ($clusterSyncCanonical)" } else { "Cluster training completed successfully ($clusterSyncCanonical)" }
            Update-TrainingStatus -Fields @{
                state                   = $finalState
                stage                   = "done"
                stageDetail             = $finalMsg
                stageIndex              = 5
                stageTotal              = 5
                progressPct             = 100
                etaSec                  = 0
                cluster_training_active = $false
                clusterTrainingActive   = $false
                lastResult              = $finalMsg
                activeVersion           = $activeVersion
                pid                     = 0
                childPid                = 0
            } -IncludeLogTail
            $finalWritten = $true
            $exitCode = 0
            Write-Log "Cluster training pipeline finished: state=$finalState, result=$finalMsg"
        } catch {
            if ($tmpNodesFile -and (Test-Path -LiteralPath $tmpNodesFile)) {
                Remove-Item -LiteralPath $tmpNodesFile -Force -ErrorAction SilentlyContinue
            }
            $errMsg = $_.Exception.Message
            $script:LastErrorMsg = $errMsg
            $script:LastErrorStage = $currentStage
            Write-Log "ERROR (cluster): $errMsg"
            Update-TrainingStatus -Fields @{
                state                   = "failed"
                stage                   = $currentStage
                stageDetail             = $errMsg
                lastResult              = $errMsg
                lastError               = $errMsg
                lastErrorStage          = $currentStage
                recoveryAction          = "restoring_inference_engine"
                baseModelTag            = $BaseModelTag
                cluster_training_active = $false
                clusterTrainingActive   = $false
                pid                     = 0
                childPid                = 0
            } -IncludeLogTail
            $finalState = "failed"
            $finalWritten = $true
            $exitCode = 1
        }
    } elseif ($IsContinuousMode -and -not $DryRun) {
        $didRunContinuous = $true
        try {
            Write-Log "Starting CONTINUOUS Oflo training supervisor (method=$TrainingMethod, model=$OllamaLiveTag, cluster=$IsClusterTraining, PID=$PID, MaxRounds=$MaxRounds)"
            if ($Continuous -and -not (Test-Path -LiteralPath $StopFlagFile)) {
                Set-ContinuousModeState $true "continuous_start"
            }
            $crashRetries = 0
            $continuousProfileIdx = 0
            $maxProfileIdx = if ($cfg -and $cfg.gpu_saturation_profiles) { [Math]::Max(0, $cfg.gpu_saturation_profiles.Count - 1) } else { 4 }
            $effectiveSessionId = if (-not [string]::IsNullOrWhiteSpace($TrainingSessionId)) {
                $TrainingSessionId.Trim()
            } elseif ($FreshSession) {
                [guid]::NewGuid().ToString()
            } else {
                ""
            }
            $runFreshSession = [bool]$FreshSession
            $continuousPrewarmSent = $false
            $finalState = "stopped"
            $finalMsg = "Stopped by user"

            while ($true) {
                if (Test-OutsideTrainingWindow) {
                    $finalState = "idle"
                    $finalMsg = "Training window ended ($WindowStartLocal-$WindowEndLocal local); checkpoint saved & restoring inference engine"
                    break
                }
                if (Test-PauseForQueryRequested) {
                    $pqReason = Get-PauseForQueryReason
                    $finalState = "paused_for_query"
                    $finalMsg = "Paused for interactive query ($pqReason); checkpoint preserved & auto-resume armed"
                    break
                }
                if ((Test-Path -LiteralPath $StopFlagFile) -or -not (Test-ContinuousEnabled)) {
                    $finalState = "stopped"
                    $finalMsg = "Stopped by user"
                    break
                }

                $currentStage = "freeing_vram"
                Update-TrainingStatus -Fields @{
                    state             = "running"
                    stage             = "freeing_vram"
                    stageIndex        = 1
                    stageTotal        = 5
                    stageDetail       = "Freeing VRAM & suspending inference engine for $TrainingMethod training ($OllamaLiveTag)..."
                    method            = $TrainingMethod
                    datasets          = @($SelectedDatasetIds)
                    baseModelTag      = $BaseModelTag
                    baseModelDigest   = $BaseModelDigest
                    startedUtc        = $StartedUtc
                    continuousEnabled = $true
                    stopRequested     = $false
                    cluster_training_active = $IsClusterTraining
                    clusterTrainingActive   = $IsClusterTraining
                    pid               = $PID
                    childPid          = 0
                } -IncludeLogTail
                Stop-OllamaForTraining

                $currentStage = "train_lora"
                $winEndEpoch = Get-WindowEndEpoch
                $pyArgs = @((Join-Path $ScriptsDir "continuous_trainer.py"), "--config", $ConfigPath, "--profile-index", "$continuousProfileIdx")
                if ($MaxRounds -gt 0) { $pyArgs += @("--max-rounds", "$MaxRounds") }
                if ($StageOnExit) { $pyArgs += "--stage-on-exit" }
                if ($winEndEpoch -gt 0) { $pyArgs += @("--window-end-epoch", "$winEndEpoch") }
                if ($runFreshSession) { $pyArgs += "--fresh-session" }
                if (-not [string]::IsNullOrWhiteSpace($effectiveSessionId)) { $pyArgs += @("--session-id", $effectiveSessionId) }
                if ($continuousPrewarmSent -or $continuousProfileIdx -gt 0) { $pyArgs += "--skip-prewarm" }
                if (-not [string]::IsNullOrWhiteSpace($ParallelismMode)) { $pyArgs += @("--parallelism-mode", $ParallelismMode) }
                if ($RequireCluster) { $pyArgs += "--require-cluster" }

                $contCoordUrl = ""
                if ($IsClusterTraining) {
                    if (-not [string]::IsNullOrWhiteSpace($EffectiveCoordinatorUrl)) {
                        $contCoordUrl = $EffectiveCoordinatorUrl.Trim()
                    } elseif (-not [string]::IsNullOrWhiteSpace($env:OFLO_CLUSTER_COORDINATOR_URL)) {
                        $contCoordUrl = $env:OFLO_CLUSTER_COORDINATOR_URL.Trim()
                    } else {
                        $contCoordUrl = "http://127.0.0.1:11438"
                    }
                    $pyArgs += @("--coordinator-url", $contCoordUrl)
                }

                $contClusterTok = ""
                if (-not [string]::IsNullOrWhiteSpace($env:OFLO_CLUSTER_TOKEN)) {
                    $contClusterTok = $env:OFLO_CLUSTER_TOKEN.Trim()
                } else {
                    $contUserHome = if (-not [string]::IsNullOrWhiteSpace($env:USERPROFILE)) { $env:USERPROFILE } else { [Environment]::GetFolderPath("UserProfile") }
                    $contTokCandidates = @(
                        (Join-Path $StateDir "cluster-token.txt"),
                        (Join-Path $contUserHome "local-aide\state\cluster\gateway-token.txt"),
                        (Join-Path $contUserHome "local-aide\state\gateway-token.txt")
                    )
                    foreach ($candTok in $contTokCandidates) {
                        if ($candTok -and (Test-Path -LiteralPath $candTok)) {
                            try {
                                $tokText = (Get-Content -LiteralPath $candTok -Raw -Encoding UTF8 -ErrorAction Stop).Trim()
                                if (-not [string]::IsNullOrWhiteSpace($tokText)) {
                                    $contClusterTok = $tokText
                                    break
                                }
                            } catch { }
                        }
                    }
                }

                $pyEnv = @{
                    "OFLO_TRAINING_DIR"               = $BaseDir
                    "OFLO_CLUSTER_COORDINATOR_URL"    = $contCoordUrl
                    "HF_HOME"                         = $HfHome
                    "HUGGINGFACE_HUB_CACHE"           = (Join-Path $HfHome "hub")
                    "HF_DATASETS_CACHE"               = (Join-Path $HfHome "datasets")
                    "HF_HUB_DISABLE_SYMLINKS_WARNING" = "1"
                    "HF_HUB_DISABLE_TELEMETRY"        = "1"
                    "HF_HUB_DOWNLOAD_TIMEOUT"         = "25"
                    "HF_HUB_ETAG_TIMEOUT"             = "10"
                    "TOKENIZERS_PARALLELISM"          = "false"
                    "TQDM_ASCII"                      = " 123456789#"
                    "PYTORCH_CUDA_ALLOC_CONF"         = "max_split_size_mb:64,garbage_collection_threshold:0.7"
                    "UNSLOTH_GC_PINNED_MAX_GB"        = $(if ($cfg -and $null -ne $cfg.gc_pinned_max_gb) { "$($cfg.gc_pinned_max_gb)" } else { "4" })
                    "PYTHONUNBUFFERED"                = "1"
                    "PYTHONUTF8"                      = "1"
                    "PYTHONIOENCODING"                = "utf-8"
                }
                if (-not [string]::IsNullOrWhiteSpace($contClusterTok)) {
                    $pyEnv["OFLO_CLUSTER_TOKEN"] = $contClusterTok
                }
                $continuousPrewarmSent = $true
                Invoke-ProcessClean -Tag "continuous_trainer" -FilePath $PythonExe -ArgumentList $pyArgs -ExtraEnv $pyEnv -TimeoutSec 28800 -IgnoreExitCode -UpdateChildPid
                $rc = [int]$script:LastChildExitCode
                Write-Log "continuous_trainer.py exited with code $rc"

                if ($rc -eq 42 -or $rc -eq 43) {
                    $crashRetries = 0
                    if (-not (Test-Path -LiteralPath $PendingPromotionFile)) {
                        Write-Log "WARN: exit code $rc without pending-promotion.json; continuing/stopping safely."
                        if ($rc -eq 43) { $finalState = "stopped"; $finalMsg = "Stopped cleanly"; break }
                        continue
                    }
                    $pend = $null
                    try {
                        $pend = Get-Content -LiteralPath $PendingPromotionFile -Raw -Encoding UTF8 | ConvertFrom-Json
                    } catch {
                        Write-Log "WARN: corrupt pending-promotion.json ($($_.Exception.Message)); skipping promotion cleanly."
                        Remove-Item -LiteralPath $PendingPromotionFile -Force -ErrorAction SilentlyContinue
                        if ($rc -eq 43) { $finalState = "stopped"; $finalMsg = "Stopped cleanly"; break }
                        continue
                    }
                    $candVer = [string]$pend.version
                    $candTestLoss = $pend.testingLoss

                    $currentStage = "export_adapter"
                    Update-TrainingStatus -Fields @{
                        state       = "evaluating"
                        stage       = "export_adapter"
                        stageIndex  = 5
                        stageTotal  = 5
                        stageDetail = "Exporting $candVer (rsLoRA + shared_expert), creating Ollama candidate & freeing merged GGUF..."
                        pid         = $PID
                    } -IncludeLogTail
                    [void](Start-EvalOllama)
                    try {
                        Invoke-PyStep "export_adapter" @((Join-Path $ScriptsDir "export_adapter.py"), "--config", $ConfigPath, "--version", $candVer, "--candidate-tag", $OllamaCandTag, "--ollama-url", $EvalOllamaUrl)
                        $currentStage = "eval_and_promote"
                        Update-TrainingStatus -Fields @{
                            state = "evaluating"; stage = "eval_and_promote"; stageIndex = 5; stageTotal = 5; pid = $PID
                            stageDetail = "Evaluating $candVer on 10 probes + 88 AA probes (isolated :$EvalOllamaPort)..."
                        } -IncludeLogTail
                        $evalArgs = @(
                            (Join-Path $ScriptsDir "eval_and_promote.py"), "--config", $ConfigPath, "--version", $candVer,
                            "--live-tag", $OllamaLiveTag, "--base-tag", $OllamaBaseTag, "--candidate-tag", $OllamaCandTag,
                            "--ollama-url", $EvalOllamaUrl, "--pending-promotion", $PendingPromotionFile
                        )
                        if ($null -ne $candTestLoss) { $evalArgs += @("--testing-loss", "$candTestLoss") }
                        if ($null -ne $pend.auditLoss) { $evalArgs += @("--audit-loss", "$($pend.auditLoss)") }
                        if ($null -ne $pend.liveAuditLoss) { $evalArgs += @("--live-audit-loss", "$($pend.liveAuditLoss)") }
                        if ($null -ne $pend.auditPairedSe) { $evalArgs += @("--audit-paired-se", "$($pend.auditPairedSe)") }
                        if ($null -ne $pend.auditPairedZ) { $evalArgs += @("--audit-paired-z", "$($pend.auditPairedZ)") }
                        Invoke-PyStep "eval_and_promote" $evalArgs
                    } finally { Stop-EvalOllama }

                    Remove-Item -LiteralPath $PendingPromotionFile -Force -ErrorAction SilentlyContinue

                    $wasPromoted = $false
                    $latestRep = Join-Path $ReportsDir "latest.json"
                    $consecRej = 0
                    if (Test-Path -LiteralPath $latestRep) {
                        try {
                            $rep = Get-Content -LiteralPath $latestRep -Raw -Encoding UTF8 | ConvertFrom-Json
                            $wasPromoted = ($rep.promoted -eq $true)
                            if ($null -ne $rep.consecutive_rejections) { $consecRej = [int]$rep.consecutive_rejections }
                            if ($wasPromoted) {
                                $activeVersion = $candVer; $finalState = "promoted"
                                $finalMsg = "Promoted $candVer (overwrote $OllamaLiveTag & synced local-aide)"
                            } else {
                                $finalMsg = "Kept $activeVersion ($($rep.decision))"
                            }
                        } catch { }
                    }
                    Update-ContinuousMetricsAfterEval -Promoted $wasPromoted -NewTestingLoss $candTestLoss -DeltaPromoted $(if ($wasPromoted) { 1 } else { 0 })
                    if (-not $wasPromoted -and $consecRej -ge $MaxConsecRejections) {
                        Set-ContinuousModeState $false "max_consecutive_rejections"
                        $finalState = "paused_rejections"
                        $finalMsg = "Paused after $consecRej consecutive rejections (active=$activeVersion)"
                        Update-TrainingStatus -Fields @{ loopHealth = "paused_rejections"; consecutiveRejections = $consecRej } -IncludeLogTail
                        break
                    }
                    if (Test-OutsideTrainingWindow) {
                        if (-not $wasPromoted) { $finalState = "idle" }
                        $finalMsg = "Training window ended ($WindowStartLocal-$WindowEndLocal local); checkpoint saved & restoring inference engine"
                        break
                    }
                    if (Test-PauseForQueryRequested) {
                        $pqReason = Get-PauseForQueryReason
                        $finalState = "paused_for_query"
                        $finalMsg = "Paused for interactive query ($pqReason); checkpoint preserved & auto-resume armed"
                        break
                    }
                    if ($rc -eq 43 -or (Test-Path -LiteralPath $StopFlagFile) -or -not (Test-ContinuousEnabled)) {
                        if (-not $wasPromoted) { $finalState = "done" }
                        break
                    }
                    if ($MaxRounds -gt 0) {
                        Set-ContinuousModeState $false "max_rounds_complete"
                        if (-not $wasPromoted) { $finalState = "done" }
                        break
                    }
                    $runFreshSession = $false
                    continue
                }

                $isNativeCudaAbort = ($rc -in @(3, -1073741819, -1073740791, 3221225477, 3221226505))
                if ($rc -eq 44 -or ($isNativeCudaAbort -and $continuousProfileIdx -lt $maxProfileIdx)) {
                    if ($continuousProfileIdx -lt $maxProfileIdx) {
                        $continuousProfileIdx++
                        $crashRetries = 0
                        $reasonTag = if ($rc -eq 44) { "CUDA OOM (exit 44)" } else { "Native CUDA/C++ abort (exit $rc)" }
                        Write-Log "$reasonTag step-down requested; relaunching continuous_trainer cleanly at profile-index=$continuousProfileIdx/$maxProfileIdx..."
                        Update-TrainingStatus -Fields @{
                            state       = "running"
                            stage       = "train_lora"
                            stageDetail = "$reasonTag recovery: stepping down to safer VRAM profile #$continuousProfileIdx..."
                        } -IncludeLogTail
                        Stop-ActiveChild
                        Start-Sleep -Seconds 5
                        [void](Wait-ForGpuVramFree -MinFreeMiB 18000 -MaxChecks 10 -IntervalSec 2)
                        continue
                    }
                    throw "continuous_trainer exhausted all VRAM saturation profiles with CUDA OOM (exit $rc)"
                }

                if ($rc -eq 0) {
                    if (Test-OutsideTrainingWindow) {
                        $finalState = "idle"
                        $finalMsg = "Training window ended ($WindowStartLocal-$WindowEndLocal local); checkpoint saved cleanly & restoring inference engine"
                        break
                    }
                    if (Test-PauseForQueryRequested) {
                        $pqReason = Get-PauseForQueryReason
                        $finalState = "paused_for_query"
                        $finalMsg = "Paused for interactive query ($pqReason); checkpoint saved cleanly"
                        break
                    }
                    if ($MaxRounds -gt 0) {
                        Set-ContinuousModeState $false "max_rounds_complete"
                        $finalState = "done"
                        $finalMsg = "Completed $MaxRounds round(s) cleanly"
                        break
                    }
                    if ((Test-Path -LiteralPath $StopFlagFile) -or -not (Test-ContinuousEnabled)) {
                        $finalState = "stopped"
                        $finalMsg = "Stopped cleanly"
                        break
                    }
                    Write-Log "continuous_trainer completed a cycle cleanly (exit 0); starting next continuous cycle with fresh dataset..."
                    $runFreshSession = $false
                    Start-Sleep -Seconds 2
                    continue
                }

                if (Test-PauseForQueryRequested) {
                    $pqReason = Get-PauseForQueryReason
                    $finalState = "paused_for_query"
                    $finalMsg = "Paused for interactive query ($pqReason); checkpoint preserved"
                    break
                }

                if ((Test-Path -LiteralPath $StopFlagFile) -or -not (Test-ContinuousEnabled)) {
                    $finalState = "stopped"
                    $finalMsg = "Stopped by user"
                    break
                }

                $crashRetries++
                $backoffSec = Get-CrashBackoffSeconds -Attempt $crashRetries
                Write-Log "WARN: continuous_trainer unexpected exit $rc (retry $crashRetries/$($script:MaxCrashRetries); backoff=${backoffSec}s)"
                if ($crashRetries -ge $script:MaxCrashRetries) {
                    throw "continuous_trainer crashed $($script:MaxCrashRetries) consecutive times (last exit=$rc)"
                }
                Stop-ActiveChild
                Update-TrainingStatus -Fields @{
                    state       = "running"
                    stage       = "train_lora"
                    stageDetail = "Unexpected trainer exit ($rc); retry $crashRetries/$($script:MaxCrashRetries) after ${backoffSec}s backoff..."
                } -IncludeLogTail
                if (-not (Wait-InterruptibleBackoff -Seconds $backoffSec)) {
                    if (Test-OutsideTrainingWindow) {
                        $finalState = "idle"
                        $finalMsg = "Training window ended ($WindowStartLocal-$WindowEndLocal local); restoring inference engine"
                    } elseif (Test-PauseForQueryRequested) {
                        $pqReason = Get-PauseForQueryReason
                        $finalState = "paused_for_query"
                        $finalMsg = "Paused for interactive query ($pqReason); checkpoint preserved"
                    } else {
                        $finalState = "stopped"
                        $finalMsg = "Stopped by user"
                    }
                    break
                }
                [void](Wait-ForGpuVramFree -MinFreeMiB 18000 -MaxChecks 10 -IntervalSec 2)
            }

            Remove-Item -LiteralPath $StopFlagFile -Force -ErrorAction SilentlyContinue
            $curAfter = Read-TrainingStatus
            $isPausedQuery = ($finalState -eq "paused_for_query")
            Update-TrainingStatus -Fields @{
                state             = $finalState
                stage             = if ($isPausedQuery) { "paused_for_query" } else { "done" }
                stageDetail       = $finalMsg
                stageIndex        = 5
                stageTotal        = 5
                progressPct       = if ($isPausedQuery) { if ($curAfter -and $null -ne $curAfter.progressPct) { $curAfter.progressPct } else { 0 } } else { 100 }
                etaSec            = 0
                continuousEnabled = (Test-ContinuousEnabled)
                pausedForQuery    = $isPausedQuery
                stopRequested     = $false
                lastResult        = $finalMsg
                activeVersion     = if ($curAfter -and $curAfter.activeVersion) { [string]$curAfter.activeVersion } else { $activeVersion }
                pid               = 0
                childPid          = 0
            } -IncludeLogTail
            $finalWritten = $true
            Write-Log "Continuous supervisor finished cleanly: state=$finalState, result=$finalMsg"
        } catch {
            $errMsg = $_.Exception.Message
            $script:LastErrorMsg = $errMsg
            $script:LastErrorStage = $currentStage
            Write-Log "ERROR (continuous): $errMsg"
            Remove-Item -LiteralPath $StopFlagFile -Force -ErrorAction SilentlyContinue
            Update-TrainingStatus -Fields @{
                state             = "failed"
                stage             = $currentStage
                stageDetail       = $errMsg
                lastResult        = $errMsg
                lastError         = $errMsg
                lastErrorStage    = $currentStage
                recoveryAction    = "restoring_inference_engine"
                baseModelTag      = $BaseModelTag
                continuousEnabled = (Test-ContinuousEnabled)
                pausedForQuery    = $false
                stopRequested     = $false
                pid               = 0
                childPid          = 0
            } -IncludeLogTail
            $finalWritten = $true
            $exitCode = 1
        }
    } else {
        try {
            Write-Log "Starting Oflo local training pipeline (method=$TrainingMethod, model=$OllamaLiveTag, PID=$PID, Python=$PythonExe, Force=$Force, MaxSteps=$MaxSteps, DryRun=$DryRun)"
            Update-TrainingStatus -Fields @{
                state             = "running"
                stage             = "freeing_vram"
                stageDetail       = "Freeing GPU VRAM for $TrainingMethod training..."
                stageIndex        = 1
                stageTotal        = 5
                method            = $TrainingMethod
                datasets          = @($SelectedDatasetIds)
                baseModelTag      = $BaseModelTag
                baseModelDigest   = $BaseModelDigest
                startedUtc        = $StartedUtc
                etaSec            = $null
                step              = 0
                totalSteps        = 0
                epoch             = 0.0
                totalEpochs       = 0.0
                progressPct       = 0
                loss              = $null
                startLoss         = $null
                bestLoss          = $null
                evalLoss          = $null
                learningRate      = $null
                gradNorm          = $null
                trainTokensPerSec = $null
                samplesPerSec     = $null
                lossHistory       = @()
                evalLossHistory   = @()
                downloadGb        = 0.0
                downloadTotalGb   = 0.0
                baselineScore     = $baselineScore
                lastScore         = $lastScore
                lastResult        = ""
                activeVersion     = $activeVersion
                pid               = $PID
                childPid          = 0
            } -IncludeLogTail

            # Stage 1: Free VRAM & pause Ollama daemon so LAN traffic cannot reload model mid-training
            $currentStage = "freeing_vram"
            Stop-OllamaForTraining

            # Stage 2: Prepare dataset
            $currentStage = "prepare_dataset"
            Update-TrainingStatus -Fields @{
                state       = "running"
                stage       = $currentStage
                stageIndex  = 2
                stageTotal  = 5
                stageDetail = "Preparing, redacting, and filtering dataset..."
                progressPct = 0
                pid         = $PID
            } -IncludeLogTail
            Invoke-PyStep "prepare_dataset" @((Join-Path $ScriptsDir "prepare_dataset.py"), "--status-file", $StatusPath)

            if (Test-PauseForQueryRequested) {
                $pqReason = Get-PauseForQueryReason
                $pqMsg = "Paused for interactive query ($pqReason) after dataset preparation; auto-resume armed"
                Write-Log $pqMsg
                Remove-Item -LiteralPath $StopFlagFile -Force -ErrorAction SilentlyContinue
                Update-TrainingStatus -Fields @{
                    state             = "paused_for_query"
                    stage             = "paused_for_query"
                    stageDetail       = $pqMsg
                    lastResult        = $pqMsg
                    continuousEnabled = (Test-ContinuousEnabled)
                    pausedForQuery    = $true
                    stopRequested     = $false
                    activeVersion     = $activeVersion
                    pid               = 0
                    childPid          = 0
                } -IncludeLogTail
                $finalState = "paused_for_query"
                $finalWritten = $true
                $exitCode = 0
            } elseif (-not $DryRun -and (-not (Test-Path $TrainJsonl) -or (Get-Item $TrainJsonl).Length -eq 0)) {
                $msg = "Skipped: no new training rows in $TrainJsonl yet"
                Write-Log $msg
                Update-TrainingStatus -Fields @{
                    state         = "idle"
                    stage         = "no_new_data"
                    stageDetail   = $msg
                    lastResult    = $msg
                    lastScore     = $lastScore
                    activeVersion = $activeVersion
                    pid           = 0
                    childPid      = 0
                } -IncludeLogTail
                $finalState = "idle"
                $finalWritten = $true
                $exitCode = 0
            } else {
                # Stage 3: Train LoRA (with automatic process-level CUDA OOM step-down retry)
                $currentStage = "train_lora"
                $maxProfileIdx = if ($cfg -and $cfg.gpu_saturation_profiles) { [Math]::Max(0, $cfg.gpu_saturation_profiles.Count - 1) } else { 4 }
                $trainPyEnv = @{
                    "OFLO_TRAINING_DIR"               = $BaseDir
                    "HF_HOME"                         = $HfHome
                    "HUGGINGFACE_HUB_CACHE"           = (Join-Path $HfHome "hub")
                    "HF_DATASETS_CACHE"               = (Join-Path $HfHome "datasets")
                    "HF_HUB_DISABLE_SYMLINKS_WARNING" = "1"
                    "HF_HUB_DISABLE_TELEMETRY"        = "1"
                    "HF_HUB_DOWNLOAD_TIMEOUT"         = "25"
                    "HF_HUB_ETAG_TIMEOUT"             = "10"
                    "TOKENIZERS_PARALLELISM"          = "false"
                    "TQDM_ASCII"                      = " 123456789#"
                    "PYTORCH_CUDA_ALLOC_CONF"         = "max_split_size_mb:128,garbage_collection_threshold:0.8"
                    "UNSLOTH_GC_PINNED_MAX_GB"        = $(if ($cfg -and $null -ne $cfg.gc_pinned_max_gb) { "$($cfg.gc_pinned_max_gb)" } else { "4" })
                    "PYTHONUNBUFFERED"                = "1"
                    "PYTHONUTF8"                      = "1"
                    "PYTHONIOENCODING"                = "utf-8"
                }
                $trainProfileIdx = 0
                $pausedMidTrain = $false
                while ($true) {
                    Update-TrainingStatus -Fields @{
                        state       = "running"
                        stage       = $currentStage
                        stageIndex  = 3
                        stageTotal  = 5
                        stageDetail = $(if ($trainProfileIdx -eq 0) { "Launching Unsloth Direct-GGUF QLoRA trainer..." } else { "CUDA OOM recovery: retrying train_lora on VRAM profile #$trainProfileIdx..." })
                        progressPct = 0
                        pid         = $PID
                    } -IncludeLogTail
                    $trainArgs = @((Join-Path $ScriptsDir "train_lora.py"), "--config", $ConfigPath, "--profile-index", "$trainProfileIdx")
                    if ($MaxSteps -gt 0) { $trainArgs += @("--max-steps", "$MaxSteps") }
                    if ($DryRun) { $trainArgs += "--dry-run" }
                    Invoke-ProcessClean -Tag "train_lora" -FilePath $PythonExe -ArgumentList $trainArgs -ExtraEnv $trainPyEnv -TimeoutSec 28800 -IgnoreExitCode -UpdateChildPid
                    $trainRc = [int]$script:LastChildExitCode
                    if (Test-PauseForQueryRequested) {
                        $pqReason = Get-PauseForQueryReason
                        $pqMsg = "Paused for interactive query ($pqReason); checkpoint saved cleanly"
                        Write-Log $pqMsg
                        Remove-Item -LiteralPath $StopFlagFile -Force -ErrorAction SilentlyContinue
                        Update-TrainingStatus -Fields @{
                            state             = "paused_for_query"
                            stage             = "paused_for_query"
                            stageDetail       = $pqMsg
                            lastResult        = $pqMsg
                            continuousEnabled = (Test-ContinuousEnabled)
                            pausedForQuery    = $true
                            stopRequested     = $false
                            activeVersion     = $activeVersion
                            pid               = 0
                            childPid          = 0
                        } -IncludeLogTail
                        $finalState = "paused_for_query"
                        $finalWritten = $true
                        $pausedMidTrain = $true
                        $exitCode = 0
                        break
                    }
                    if ($trainRc -eq 0) {
                        break
                    }
                    if ($trainRc -eq 44 -and -not $DryRun -and $trainProfileIdx -lt $maxProfileIdx) {
                        $trainProfileIdx++
                        Write-Log "CUDA OOM step-down requested by train_lora (exit 44); relaunching cleanly at profile-index=$trainProfileIdx/$maxProfileIdx..."
                        Stop-ActiveChild
                        Start-Sleep -Seconds 5
                        [void](Wait-ForGpuVramFree -MinFreeMiB 18000 -MaxChecks 10 -IntervalSec 2)
                        continue
                    }
                    $detail = if ($script:LastChildErrorLine) { ": $($script:LastChildErrorLine)" } else { "" }
                    throw "train_lora failed (exit $trainRc)$detail"
                }

                if (-not $pausedMidTrain) {
                    $mid = Read-TrainingStatus
                    if ($mid -and $mid.activeVersion) { $activeVersion = [string]$mid.activeVersion }

                    # Stage 4: Export adapter (start isolated eval Ollama so `ollama create` never hits llama-router)
                    $currentStage = "export_adapter"
                    if (-not $DryRun) { [void](Start-EvalOllama) }
                    try {
                        Update-TrainingStatus -Fields @{
                            state = "running"; stage = $currentStage; stageIndex = 4; stageTotal = 5; pid = $PID
                            stageDetail = "Exporting PEFT adapter to GGUF and merging shard 1..."; progressPct = 0
                        } -IncludeLogTail
                        $exportArgs = @((Join-Path $ScriptsDir "export_adapter.py"), "--config", $ConfigPath, "--candidate-tag", $OllamaCandTag, "--ollama-url", $EvalOllamaUrl)
                        if ($DryRun) { $exportArgs += "--dry-run" }
                        Invoke-PyStep "export_adapter" $exportArgs

                        # Stage 5: Evaluate & Promote
                        $finalState = "idle"
                        $finalMsg   = "Dry run completed successfully"
                        if (-not $DryRun) {
                            $currentStage = "eval_and_promote"
                            Update-TrainingStatus -Fields @{
                                state = "evaluating"; stage = $currentStage; stageIndex = 5; stageTotal = 5; pid = $PID
                                stageDetail = "Evaluating live vs candidate on probes (isolated :$EvalOllamaPort)..."; progressPct = 0
                            } -IncludeLogTail
                            Invoke-PyStep "eval_and_promote" @(
                                (Join-Path $ScriptsDir "eval_and_promote.py"), "--config", $ConfigPath,
                                "--live-tag", $OllamaLiveTag, "--base-tag", $OllamaBaseTag,
                                "--candidate-tag", $OllamaCandTag, "--ollama-url", $EvalOllamaUrl
                            )

                            $latestRep = Join-Path $ReportsDir "latest.json"
                            if (Test-Path $latestRep) {
                                try {
                                    $rep = Get-Content $latestRep -Raw -Encoding UTF8 | ConvertFrom-Json
                                    $candScore = $null
                                    if ($rep.candidate) {
                                        if ($null -ne $rep.candidate.score)     { $candScore = $rep.candidate.score }
                                        elseif ($null -ne $rep.candidate.score_pct) { $candScore = $rep.candidate.score_pct }
                                    }
                                    $liveScore = $null
                                    if ($rep.live) {
                                        if ($null -ne $rep.live.score)     { $liveScore = $rep.live.score }
                                        elseif ($null -ne $rep.live.score_pct) { $liveScore = $rep.live.score_pct }
                                    }
                                    if ($null -ne $liveScore) { $baselineScore = $liveScore }

                                    if ($rep.promoted -eq $true) {
                                        $finalState = "promoted"
                                        $finalMsg   = "Promoted candidate adapter"
                                        if ($null -ne $candScore) { $lastScore = $candScore }
                                        $latestPtr = Join-Path $AdaptersDir "latest.txt"
                                        if (Test-Path $latestPtr) {
                                            $verTxt = (Get-Content $latestPtr -Raw -Encoding UTF8).Trim()
                                            if ($verTxt) { $activeVersion = $verTxt }
                                        }
                                        Write-Log "Promotion succeeded; committing trained inbox hashes..."
                                        Invoke-PyStep "commit_hashes" @((Join-Path $ScriptsDir "prepare_dataset.py"), "--commit-hashes", "--status-file", $StatusPath)
                                    } else {
                                        $finalState = "idle"
                                        $finalMsg   = "Completed; kept current live model ($($rep.decision))"
                                        if ($null -ne $liveScore) { $lastScore = $liveScore }
                                    }
                                } catch {
                                    $finalMsg = "Evaluation finished (report parse note: $($_.Exception.Message))"
                                }
                            }
                        }
                    } finally {
                        Stop-EvalOllama
                    }

                    Update-TrainingStatus -Fields @{
                        state         = $finalState
                        stage         = "done"
                        stageDetail   = $finalMsg
                        stageIndex    = 5
                        stageTotal    = 5
                        progressPct   = 100
                        etaSec        = 0
                        baselineScore = $baselineScore
                        lastScore     = $lastScore
                        lastResult    = $finalMsg
                        activeVersion = $activeVersion
                        pid           = 0
                        childPid      = 0
                    } -IncludeLogTail
                    $finalWritten = $true
                    Write-Log "Pipeline finished: state=$finalState, result=$finalMsg"
                    $exitCode = 0
                }
            }
        } catch {
            $errMsg = $_.Exception.Message
            $script:LastErrorMsg = $errMsg
            $script:LastErrorStage = $currentStage
            Write-Log "ERROR: $errMsg"
            Update-TrainingStatus -Fields @{
                state          = "failed"
                stage          = $currentStage
                stageDetail    = $errMsg
                lastResult     = $errMsg
                lastError      = $errMsg
                lastErrorStage = $currentStage
                recoveryAction = "restoring_inference_engine"
                baseModelTag   = $BaseModelTag
                lastScore      = $lastScore
                activeVersion  = $activeVersion
                pid            = 0
                childPid       = 0
            } -IncludeLogTail
            $finalState = "failed"
            $finalWritten = $true
            $exitCode = 1
        }
    }
} finally {
    # Guaranteed outer crash-redundancy cleanup (runs on EVERY exit, error, or interrupt):
    # 1. Clean up orphan child python.exe processes + isolated eval Ollama
    try { Stop-ActiveChild } catch { Write-Log "WARN: Stop-ActiveChild failed in finally: $($_.Exception.Message)" }
    try { Stop-EvalOllama } catch { }

    # 2. Release run-lock BEFORE Invoke-EngineRecovery so switch-engine.mjs --ensure sees unlocked GPU
    try { Release-RunLock } catch { }

    # 3. Guarantee training-status.json is NEVER stuck in "running" or "evaluating"
    try {
        $curSt = Read-TrainingStatus
        $isStuck = ($null -ne $curSt -and ($curSt.state -in @("running", "evaluating")))
        if (-not $finalWritten -or $isStuck) {
            $pausedNow = Test-PauseForQueryRequested
            Remove-Item -LiteralPath $StopFlagFile -Force -ErrorAction SilentlyContinue
            $fallbackState = if ($pausedNow) { "paused_for_query" } elseif ($exitCode -ne 0) { "failed" } else { "stopped" }
            $fallbackStage = if ($pausedNow) { "paused_for_query" } else { $currentStage }
            $fallbackDetail = if ($pausedNow) { "Paused for interactive query (auto-resume armed)" } elseif ($exitCode -ne 0) { "Training failed unexpectedly" } else { "Interrupted" }
            Update-TrainingStatus -Fields @{
                state             = $fallbackState
                stage             = $fallbackStage
                stageDetail       = $fallbackDetail
                lastResult        = $fallbackDetail
                lastScore         = $lastScore
                activeVersion     = $activeVersion
                continuousEnabled = (Test-ContinuousEnabled)
                pausedForQuery    = $pausedNow
                stopRequested     = $false
                pid               = 0
                childPid          = 0
            } -IncludeLogTail
        }
    } catch {
        Write-Log "WARN: failed to finalize training-status.json in finally: $($_.Exception.Message)"
    }

    # 4. ALWAYS bring oflo-engine.exe + jstack-router.exe (or Ollama) back online (up to 3 retries)
    $engineRecovered = $false
    try {
        $engineRecovered = [bool](Invoke-EngineRecovery)
    } catch {
        $script:RecoveryAction = "engine_recovery_exception"
        Write-Log "WARN: Invoke-EngineRecovery failed in finally: $($_.Exception.Message)"
    }
    try {
        if (-not $DryRun -or $script:LastErrorMsg) {
            $recPatch = @{
                recoveryAction = $script:RecoveryAction
                baseModelTag   = $BaseModelTag
            }
            if ($script:LastErrorMsg) {
                $recPatch["lastError"] = $script:LastErrorMsg
                $recPatch["lastErrorStage"] = $script:LastErrorStage
            } elseif (-not $engineRecovered) {
                $recPatch["lastError"] = "Inference engine recovery failed after 3 attempts"
                $recPatch["lastErrorStage"] = "engine_recovery"
            }
            Update-TrainingStatus -Fields $recPatch
        }
    } catch { }

    if ($didRunContinuous) {
        $cleanupScript = Join-Path $BaseDir "cleanup-storage.ps1"
        if (-not $DryRun -and ($finalState -ne "paused_for_query") -and (Test-Path -LiteralPath $cleanupScript)) {
            try {
                Write-Log "Running post-training storage cleanup (downloaded data + superseded adapters)..."
                & $cleanupScript -ConfigPath $ConfigPath -KeepPromotedPeftCount 1 -KeepRejectedCount 0 -CleanDownloadedData -PruneUnpromoted | ForEach-Object { Write-Log "[cleanup] $_" }
            } catch { Write-Log "WARN: post-training cleanup note: $($_.Exception.Message)" }
        }
    }

    try { Disable-SystemWakeLock } catch { }
    try { Release-RunLock } catch { }
}
exit $exitCode
