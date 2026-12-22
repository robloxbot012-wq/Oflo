#Requires -Version 5.1
Set-StrictMode -Version Latest

# Core pure-PowerShell 5.1+ domain module for JStack/server-mode.
# Owns: config loading & boundary validation, allowlist guards, pure OS output parsers,
# atomic UTF-8 JSON I/O, write-once baseline snapshots, single-writer lock, and 8-state reconciler.

$script:SchemaVersion = 2
$script:ValidPhases = @(
    'NormalDesktop',
    'Applying',
    'ServerModeSafe',
    'ServerModeDedicatedAI_RebootPending',
    'ServerModeDedicatedAI_Active',
    'Restoring',
    'NormalDesktop_RebootPending',
    'Degraded'
)
$script:ValidProfiles = @('Safe', 'DedicatedAI')
$script:ForbiddenDefenderExes = @('node.exe', 'powershell.exe', 'pwsh.exe', 'cmd.exe', 'python.exe', 'pythonw.exe', 'wscript.exe', 'cscript.exe', 'explorer.exe')

$script:CoreProtectedProcesses = @(
    'System', 'Idle', 'Registry', 'smss', 'csrss', 'wininit', 'winlogon', 'services', 'lsass',
    'svchost', 'dwm', 'explorer', 'sihost', 'ShellHost', 'taskhostw', 'conhost', 'OpenConsole',
    'powershell', 'pwsh', 'cmd', 'sshd', 'ssh-agent', 'wireguard',
    'Oflo', 'oflo-mcp', 'jstack-router', 'llama-server', 'ollama', 'FanControl', 'NVDisplay.Container'
)

$script:CoreProtectedServices = @(
    'RpcSs', 'RpcEptMapper', 'DcomLaunch', 'LSM', 'SamSs', 'EventLog', 'Schedule', 'Power',
    'PlugPlay', 'UserManager', 'ProfSvc', 'Winmgmt', 'Dhcp', 'Dnscache', 'nsi', 'BFE', 'mpssvc',
    'WinDefend', 'MDCoreSvc', 'SecurityHealthService', 'wscsvc', 'sshd', 'WireGuard*',
    'SharedAccess', 'LanmanServer', 'LanmanWorkstation', 'NVDisplay.ContainerLocalSystem', 'TermService'
)

$script:CoreProtectedTasks = @(
    '\LocalAideServerMode\*',
    '*Oflo*',
    '*JStack*',
    '*LocalAideEngineEnsure*',
    '*LocalAideCloudGateway*'
)

function Test-ServerModeAdmin {
    $id = [Security.Principal.WindowsIdentity]::GetCurrent()
    $p = New-Object Security.Principal.WindowsPrincipal($id)
    return $p.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

function Get-ServerModeDefaultPaths {
    param([string]$ScriptRoot)
    $root = if ($ScriptRoot) { $ScriptRoot } else { Split-Path -Parent $PSScriptRoot }
    return [ordered]@{
        Root       = $root
        StateDir   = Join-Path $root 'state'
        LogDir     = Join-Path $root 'logs'
        ConfigPath = Join-Path $root 'server-mode.local.json'
    }
}

function ConvertTo-HashtableDeep {
    param($InputObject)
    if ($null -eq $InputObject) { return $null }
    if ($InputObject -is [System.Collections.IDictionary]) {
        $ht = [ordered]@{}
        foreach ($k in $InputObject.Keys) {
            $ht[$k] = ConvertTo-HashtableDeep $InputObject[$k]
        }
        return $ht
    }
    if ($InputObject -is [System.Management.Automation.PSCustomObject]) {
        $ht = [ordered]@{}
        foreach ($prop in $InputObject.PSObject.Properties) {
            $ht[$prop.Name] = ConvertTo-HashtableDeep $prop.Value
        }
        return $ht
    }
    if (($InputObject -is [System.Collections.IEnumerable]) -and -not ($InputObject -is [string])) {
        $list = New-Object System.Collections.ArrayList
        foreach ($item in $InputObject) {
            [void]$list.Add((ConvertTo-HashtableDeep $item))
        }
        return ,($list.ToArray())
    }
    return $InputObject
}

function Write-AtomicJson {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)]$Object,
        [int]$Depth = 12
    )
    $dir = Split-Path -Parent $Path
    if ($dir -and -not (Test-Path -LiteralPath $dir)) {
        New-Item -ItemType Directory -Path $dir -Force | Out-Null
    }
    $json = ($Object | ConvertTo-Json -Depth $Depth) + "`n"
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    $tmpPath = "$Path.$PID.$([Guid]::NewGuid().ToString('N').Substring(0,8)).tmp"
    [System.IO.File]::WriteAllText($tmpPath, $json, $utf8NoBom)
    if (Test-Path -LiteralPath $Path) {
        try {
            [System.IO.File]::Replace($tmpPath, $Path, $null)
        } catch {
            Move-Item -LiteralPath $tmpPath -Destination $Path -Force
        }
    } else {
        Move-Item -LiteralPath $tmpPath -Destination $Path -Force
    }
}

function Read-JsonHashtable {
    param([Parameter(Mandatory = $true)][string]$Path)
    if (-not (Test-Path -LiteralPath $Path)) { return $null }
    $raw = [System.IO.File]::ReadAllText($Path, [System.Text.Encoding]::UTF8)
    if ([string]::IsNullOrWhiteSpace($raw)) { return $null }
    $obj = $raw | ConvertFrom-Json
    return ConvertTo-HashtableDeep $obj
}

function Get-FileSha256Hex {
    param([Parameter(Mandatory = $true)][string]$Path)
    return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Get-CurrentBootIdUtc {
    try {
        $os = Get-CimInstance -ClassName Win32_OperatingSystem -ErrorAction Stop
        return $os.LastBootUpTime.ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
    } catch {
        return (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
    }
}

function Get-DefaultServerModeConfig {
    return [ordered]@{
        schemaVersion                 = $script:SchemaVersion
        defaultProfile                = 'DedicatedAI'
        allowedHostnames              = @()
        cpuMinStateAcPct              = 5
        videoIdleSecAc                = 600
        win32PrioritySeparationHex    = '0x18'
        closeBrowsersInSafe           = $false
        closeBrowsersInDedicatedAI    = $false
        disableHypervisorLaunch       = $false
        includeWslShutdown            = $true
        terminalIdleThresholdMb       = 500
        ramGuardDelaySec              = 45
        protectedProcesses            = @($script:CoreProtectedProcesses)
        protectedCommandLinePatterns  = @('llama-router\.mjs', 'local-aide-mcp\.mjs', 'oflo-mcp', 'cloud-gateway\.mjs')
        protectedServices             = @($script:CoreProtectedServices)
        protectedTasks                = @($script:CoreProtectedTasks)
        safeDisableServices           = @('SysMain', 'WSearch', 'DiagTrack', 'Spooler', 'WSAIFabricSvc', 'lfsvc', 'MapsBroker')
        dedicatedAIDisableServices    = @(
            'SaladBowl', 'FvSvc', 'NvContainerLocalSystem', 'GigabyteUpdateService',
            'AMD Crash Defender Service', 'AMD External Events Utility', 'AmdPpkgSvc',
            'AdobeUpdateService', 'AdobeARMservice', 'AGMService', 'AGSService'
        )
        safeDisableTasks              = @(
            'StartCN', 'StartDVR', 'Launch Adobe CCXProcess', 'AMD Install Manager*', 'OneDrive*',
            'MicrosoftEdgeUpdateTaskMachine*', 'GoogleUpdaterTaskSystem*', 'XblGameSaveTask',
            'Microsoft Compatibility Appraiser', 'ProgramDataUpdater', 'Consolidator', 'UsbCeip'
        )
        dedicatedAIDisableTasks       = @(
            'AMDRyzenMasterSDKTask', 'NvDriverUpdateCheckDaily_*', 'NVIDIA App SelfUpdate_*',
            'NvTmRep*', 'NvProfileUpdater*'
        )
        safeDisableStartupRun         = @('Docker Desktop', 'OneDrive', 'AMDNoiseSuppression', 'Discord', 'Spotify', 'Steam', 'EpicGamesLauncher', 'Teams')
        safeKillProcesses             = @('Docker Desktop', 'com.docker.backend', 'com.docker.build', 'docker-scout', 'OneDrive', 'PhoneExperienceHost', 'CrossDeviceResume', 'Widgets', 'GameBar', 'CCXProcess', 'Creative Cloud', 'AdobeIPCBroker')
        dedicatedAIKillProcesses      = @(
            'Salad.Bowl.Service', 'SaladBowl', 'GPUQuery_External_x64',
            'NVIDIA Overlay', 'NVIDIA Share', 'nvsphelper64', 'PresentMon_x64', 'FvContainer', 'FvContainer.System',
            'RadeonSoftware', 'AMDRSServ', 'AMDRSSrcExt', 'AMDNoiseSuppression',
            'Adobe Desktop Service', 'AdobeNotificationClient', 'CoreSync'
        )
        dedicatedAIKillCmdLinePatterns = @('Adobe Creative Cloud Experience')
        extraDisableServices          = @()
        extraDisableTasks             = @()
        extraKillProcesses            = @()
        extraDisableStartupRun        = @()
        extraQuarantineStartupFiles   = @()
        defenderExcludePaths          = @()
        defenderExcludeProcesses      = @()
        firewallPorts                 = @(11434, 11435)
        inference                     = [ordered]@{
            endpoint          = 'http://127.0.0.1:11434'
            engineEndpoint    = 'http://127.0.0.1:11436'
            protocol          = 'openai'
            model             = ''
            priorityClass     = 'High'
            priorityProcesses = @('llama-server', 'jstack-router', 'ollama')
        }
    }
}

function Test-SafeNamePattern {
    param([string]$Value)
    if ([string]::IsNullOrWhiteSpace($Value)) { return $false }
    return ($Value -match '^[A-Za-z0-9_.\-\*\\ /()\$]+$')
}

function Test-ValidDefenderPath {
    param([string]$PathValue)
    if ([string]::IsNullOrWhiteSpace($PathValue)) { return $false }
    if ($PathValue.Contains('*') -or $PathValue.Contains('?')) { return $false }
    $trimmed = $PathValue.Trim().TrimEnd('\')
    # Reject bare drive roots like C: or C:\
    if ($trimmed -match '^[A-Za-z]:$') { return $false }
    # Reject Windows/System32 broad roots
    if ($trimmed -match '^[A-Za-z]:\\Windows(\\|$)') { return $false }
    return ($trimmed -match '^[A-Za-z]:\\.+')
}

function Test-ValidDefenderProcess {
    param([string]$ProcValue)
    if ([string]::IsNullOrWhiteSpace($ProcValue)) { return $false }
    if ($ProcValue.Contains('*') -or $ProcValue.Contains('?')) { return $false }
    $leaf = [System.IO.Path]::GetFileName($ProcValue.Trim()).ToLowerInvariant()
    if ([string]::IsNullOrWhiteSpace($leaf) -or -not $leaf.EndsWith('.exe')) { return $false }
    if ($script:ForbiddenDefenderExes -contains $leaf) { return $false }
    return $true
}

function Merge-UniqueStringArray {
    param([object[]]$Base, [object[]]$Extra)
    $seen = New-Object 'System.Collections.Generic.HashSet[string]' ([System.StringComparer]::OrdinalIgnoreCase)
    $out = New-Object System.Collections.ArrayList
    foreach ($arr in @($Base, $Extra)) {
        if ($null -eq $arr) { continue }
        foreach ($item in @($arr)) {
            $s = [string]$item
            if (-not [string]::IsNullOrWhiteSpace($s) -and $seen.Add($s)) {
                [void]$out.Add($s)
            }
        }
    }
    return ,($out.ToArray())
}

function Import-ServerModeConfig {
    param(
        [string]$ConfigPath,
        [string]$ScriptRoot
    )
    $cfg = Get-DefaultServerModeConfig
    $resolvedPath = $null
    $candidates = @()
    if (-not [string]::IsNullOrWhiteSpace($ConfigPath)) {
        $candidates += $ConfigPath
    }
    if (-not [string]::IsNullOrWhiteSpace($env:SERVER_MODE_CONFIG)) {
        $candidates += $env:SERVER_MODE_CONFIG
    }
    if (-not [string]::IsNullOrWhiteSpace($ScriptRoot)) {
        $candidates += (Join-Path $ScriptRoot 'server-mode.json')
        $candidates += (Join-Path $ScriptRoot 'server-mode.local.json')
    }
    $candidates += 'C:\ProgramData\LocalAideServerMode\config\server-mode.json'
    $candidates += 'C:\ProgramData\LocalAideServerMode\config\server-mode.local.json'

    foreach ($c in $candidates) {
        if ($c -and (Test-Path -LiteralPath $c)) {
            $resolvedPath = (Resolve-Path -LiteralPath $c).Path
            break
        }
    }

    if ($resolvedPath) {
        $user = Read-JsonHashtable -Path $resolvedPath
        if ($null -eq $user) { throw "Invalid or empty JSON config at $resolvedPath" }

        if ($user.Contains('defaultProfile')) {
            if ($script:ValidProfiles -notcontains [string]$user['defaultProfile']) {
                throw "Invalid defaultProfile '$($user['defaultProfile'])'. Expected Safe or DedicatedAI."
            }
            $cfg['defaultProfile'] = [string]$user['defaultProfile']
        }

        foreach ($intKey in @('cpuMinStateAcPct', 'videoIdleSecAc', 'terminalIdleThresholdMb', 'ramGuardDelaySec')) {
            if ($user.Contains($intKey) -and $null -ne $user[$intKey]) {
                $cfg[$intKey] = [int]$user[$intKey]
            }
        }
        if ($cfg['cpuMinStateAcPct'] -lt 0 -or $cfg['cpuMinStateAcPct'] -gt 100) {
            throw "cpuMinStateAcPct must be 0..100."
        }
        if ($cfg['videoIdleSecAc'] -lt 0) { throw "videoIdleSecAc must be >= 0." }

        foreach ($boolKey in @('allowThisHost', 'closeBrowsersInSafe', 'closeBrowsersInDedicatedAI', 'disableHypervisorLaunch', 'includeWslShutdown')) {
            if ($user.Contains($boolKey) -and $null -ne $user[$boolKey]) {
                $cfg[$boolKey] = [bool]$user[$boolKey]
            }
        }
        if ($user.Contains('allowedHostnames') -and $null -ne $user['allowedHostnames']) {
            $cfg['allowedHostnames'] = Merge-UniqueStringArray @() $user['allowedHostnames']
        }

        if ($user.Contains('win32PrioritySeparationHex') -and $user['win32PrioritySeparationHex']) {
            $hex = [string]$user['win32PrioritySeparationHex']
            if ($hex -notmatch '^0x[0-9A-Fa-f]{1,4}$') {
                throw "Invalid win32PrioritySeparationHex '$hex'."
            }
            $cfg['win32PrioritySeparationHex'] = $hex
        }

        # Union protected allowlists (user can extend protections, NEVER shrink core protections)
        $cfg['protectedProcesses'] = Merge-UniqueStringArray $cfg['protectedProcesses'] $user['protectedProcesses']
        $cfg['protectedCommandLinePatterns'] = Merge-UniqueStringArray $cfg['protectedCommandLinePatterns'] $user['protectedCommandLinePatterns']
        $cfg['protectedServices'] = Merge-UniqueStringArray $cfg['protectedServices'] $user['protectedServices']
        $cfg['protectedTasks'] = Merge-UniqueStringArray $cfg['protectedTasks'] $user['protectedTasks']

        foreach ($listKey in @('extraDisableServices', 'extraDisableTasks', 'extraKillProcesses', 'extraDisableStartupRun', 'extraQuarantineStartupFiles')) {
            if ($user.Contains($listKey) -and $null -ne $user[$listKey]) {
                foreach ($entry in @($user[$listKey])) {
                    if (-not (Test-SafeNamePattern ([string]$entry))) {
                        throw "Rejected unsafe pattern '$entry' in $listKey."
                    }
                }
                $cfg[$listKey] = Merge-UniqueStringArray @() $user[$listKey]
            }
        }

        if ($user.Contains('defenderExcludePaths') -and $null -ne $user['defenderExcludePaths']) {
            $validPaths = @()
            foreach ($p in @($user['defenderExcludePaths'])) {
                if (-not (Test-ValidDefenderPath ([string]$p))) {
                    throw "Rejected unsafe Defender exclusion path '$p' (no wildcards, root drives, or Windows dir)."
                }
                $validPaths += [string]$p
            }
            $cfg['defenderExcludePaths'] = $validPaths
        }

        if ($user.Contains('defenderExcludeProcesses') -and $null -ne $user['defenderExcludeProcesses']) {
            $validProcs = @()
            foreach ($p in @($user['defenderExcludeProcesses'])) {
                if (-not (Test-ValidDefenderProcess ([string]$p))) {
                    throw "Rejected unsafe Defender exclusion process '$p' (generic interpreters and wildcards forbidden)."
                }
                $validProcs += [string]$p
            }
            $cfg['defenderExcludeProcesses'] = $validProcs
        }

        if ($user.Contains('firewallPorts') -and $null -ne $user['firewallPorts']) {
            $ports = @()
            foreach ($pt in @($user['firewallPorts'])) {
                $num = [int]$pt
                if ($num -lt 1 -or $num -gt 65535) { throw "Invalid firewall port $pt." }
                $ports += $num
            }
            $cfg['firewallPorts'] = $ports
        }

        if ($user.Contains('inference') -and $user['inference'] -is [System.Collections.IDictionary]) {
            foreach ($k in $user['inference'].Keys) {
                $cfg['inference'][$k] = $user['inference'][$k]
            }
        }
    }

    $cfg['_configPath'] = $resolvedPath
    return $cfg
}

function Get-OfloConfigPath {
    param([string]$OfloConfigPath)
    if (-not [string]::IsNullOrWhiteSpace($OfloConfigPath)) {
        return $OfloConfigPath
    }
    $candidates = @()
    if (-not [string]::IsNullOrWhiteSpace($env:LOCAL_AIDE_STATE_DIR)) {
        $candidates += (Join-Path $env:LOCAL_AIDE_STATE_DIR 'oflo-config.json')
    }
    if (-not [string]::IsNullOrWhiteSpace($env:USERPROFILE)) {
        $candidates += (Join-Path $env:USERPROFILE 'local-aide\state\oflo-config.json')
    }
    foreach ($c in $candidates) {
        if ($c -and (Test-Path -LiteralPath $c)) {
            return $c
        }
    }
    if ($candidates.Count -gt 0) { return $candidates[0] }
    return $null
}

function Test-OfloHostRole {
    param([string]$OfloConfigPath)
    $path = Get-OfloConfigPath -OfloConfigPath $OfloConfigPath
    if ([string]::IsNullOrWhiteSpace($path) -or -not (Test-Path -LiteralPath $path)) {
        return $false
    }
    try {
        $obj = Read-JsonHashtable -Path $path
        if ($null -ne $obj -and $obj.Contains('role') -and $null -ne $obj['role']) {
            return ([string]$obj['role']).Trim() -ieq 'Host'
        }
    } catch {}
    return $false
}

function Test-ServerModeHostAllowed {
    param(
        [string]$ComputerName = $env:COMPUTERNAME,
        [Parameter(Mandatory = $true)]$Config,
        [switch]$ForceHost,
        [string]$OfloConfigPath,
        [switch]$SkipOfloRoleCheck,
        [switch]$SkipServerMarkerCheck
    )
    if ($ForceHost) { return $true }
    if ($env:SERVER_MODE_ALLOW_HOST -eq '1') { return $true }
    if ($Config.Contains('allowThisHost') -and [bool]$Config['allowThisHost']) { return $true }
    if (-not $SkipOfloRoleCheck -and (Test-OfloHostRole -OfloConfigPath $OfloConfigPath)) { return $true }
    $cn = if ($ComputerName) { $ComputerName.Trim() } else { '' }
    if ($cn -and $Config.Contains('allowedHostnames') -and $null -ne $Config['allowedHostnames']) {
        foreach ($allowed in @($Config['allowedHostnames'])) {
            $a = [string]$allowed
            if (-not [string]::IsNullOrWhiteSpace($a) -and ($cn -ieq $a.Trim() -or $cn -like $a.Trim())) {
                return $true
            }
        }
    }
    return $false
}

function Test-WildcardListMatch {
    param([string]$Target, [object[]]$Patterns)
    if ([string]::IsNullOrWhiteSpace($Target) -or $null -eq $Patterns) { return $false }
    foreach ($pat in @($Patterns)) {
        $p = [string]$pat
        if ([string]::IsNullOrWhiteSpace($p)) { continue }
        if ($Target -like $p) { return $true }
    }
    return $false
}

function Test-ProtectedProcess {
    param(
        [string]$ProcessName,
        [string]$CommandLine,
        [Parameter(Mandatory = $true)]$Config
    )
    $cleanName = if ($ProcessName) { $ProcessName -replace '\.exe$', '' } else { '' }
    if (Test-WildcardListMatch -Target $cleanName -Patterns $Config['protectedProcesses']) { return $true }
    if ($ProcessName -and (Test-WildcardListMatch -Target $ProcessName -Patterns $Config['protectedProcesses'])) { return $true }
    if (-not [string]::IsNullOrWhiteSpace($CommandLine) -and $Config['protectedCommandLinePatterns']) {
        foreach ($rx in @($Config['protectedCommandLinePatterns'])) {
            if ([string]::IsNullOrWhiteSpace([string]$rx)) { continue }
            if ($CommandLine -match [string]$rx) { return $true }
        }
    }
    return $false
}

function Test-ProtectedService {
    param(
        [Parameter(Mandatory = $true)][string]$ServiceName,
        [Parameter(Mandatory = $true)]$Config
    )
    return (Test-WildcardListMatch -Target $ServiceName -Patterns $Config['protectedServices'])
}

function Test-ProtectedTask {
    param(
        [string]$TaskPath,
        [Parameter(Mandatory = $true)][string]$TaskName,
        [Parameter(Mandatory = $true)]$Config
    )
    $full = if ($TaskPath) { "$TaskPath$TaskName" } else { $TaskName }
    if (Test-WildcardListMatch -Target $TaskName -Patterns $Config['protectedTasks']) { return $true }
    if (Test-WildcardListMatch -Target $full -Patterns $Config['protectedTasks']) { return $true }
    return $false
}

function Test-ProtectedWebView2 {
    param(
        [int]$ParentProcessId,
        [object[]]$AllProcesses,
        [Parameter(Mandatory = $true)]$Config
    )
    if ($ParentProcessId -le 0 -or $null -eq $AllProcesses) { return $true }
    $parent = @($AllProcesses | Where-Object { [int]$_.ProcessId -eq $ParentProcessId }) | Select-Object -First 1
    if ($null -eq $parent) { return $false }
    $pName = [string]$parent.Name
    $pCmd = [string]$parent.CommandLine
    return (Test-ProtectedProcess -ProcessName $pName -CommandLine $pCmd -Config $Config)
}

function Test-IdleRunawayTerminal {
    param(
        [int]$TerminalPid,
        [long]$PrivateMemoryBytes,
        [int]$ThresholdMb,
        [object[]]$AllProcesses
    )
    if ($PrivateMemoryBytes -lt ([long]$ThresholdMb * 1MB)) { return $false }
    $children = @($AllProcesses | Where-Object { [int]$_.ParentProcessId -eq $TerminalPid })
    $nonShellChildren = @($children | Where-Object { ([string]$_.Name) -notmatch '^(OpenConsole|conhost|powershell|pwsh|cmd)\.exe$' })
    if ($nonShellChildren.Count -gt 0) { return $false }
    $shellPids = @($children | Where-Object { ([string]$_.Name) -match '^(powershell|pwsh|cmd)\.exe$' } | ForEach-Object { [int]$_.ProcessId })
    if ($shellPids.Count -gt 0) {
        $grandChildren = @($AllProcesses | Where-Object { $shellPids -contains ([int]$_.ParentProcessId) })
        if ($grandChildren.Count -gt 0) { return $false }
    }
    return $true
}

# --- Pure Parsers ---

function Parse-PowerCfgActiveGuid {
    param([string]$PowerCfgText)
    if ([string]::IsNullOrWhiteSpace($PowerCfgText)) { return $null }
    $lines = $PowerCfgText -split "`r?`n"
    # First check for /list active marker (*)
    $activeLine = @($lines | Where-Object { $_ -match '\*\s*$' }) | Select-Object -First 1
    if (-not $activeLine) {
        # Fallback for /getactivescheme single line
        $activeLine = @($lines | Where-Object { $_ -match 'Power Scheme GUID:' }) | Select-Object -First 1
    }
    if (-not $activeLine) { return $null }
    if ($activeLine -match '([0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12})') {
        $guid = $Matches[1].ToLowerInvariant()
        $name = ''
        if ($activeLine -match '\(([^)]+)\)') { $name = $Matches[1].Trim() }
        return [pscustomobject]@{ Guid = $guid; Name = $name }
    }
    return $null
}

function Parse-PowerCfgAcIndex {
    param([string]$QueryOutput)
    if ([string]::IsNullOrWhiteSpace($QueryOutput)) { return $null }
    $lines = $QueryOutput -split "`r?`n"
    $line = @($lines | Where-Object { $_ -match 'AC Power Setting Index|AC Setting Index' }) | Select-Object -First 1
    if (-not $line) { return $null }
    if ($line -match '0x([0-9a-fA-F]+)') {
        return [Convert]::ToInt32($Matches[1], 16)
    }
    if ($line -match ':\s*(\d+)\s*$') {
        return [int]$Matches[1]
    }
    return $null
}

function Parse-NvidiaSmiXml {
    param([string]$XmlText)
    if ([string]::IsNullOrWhiteSpace($XmlText)) { return @() }
    try {
        [xml]$doc = $XmlText
    } catch {
        return @()
    }
    $parseNum = {
        param([string]$s)
        if ($s -and $s -match '([0-9]+(?:\.[0-9]+)?)') { return [double]$Matches[1] }
        return $null
    }
    $getNodeText = {
        param($Node, [string[]]$XPaths)
        foreach ($xp in $XPaths) {
            $n = $Node.SelectSingleNode($xp)
            if ($null -ne $n -and -not [string]::IsNullOrWhiteSpace($n.InnerText)) {
                return $n.InnerText.Trim()
            }
        }
        return ''
    }
    $gpus = New-Object System.Collections.ArrayList
    $idx = 0
    $gpuNodes = $doc.SelectNodes('/nvidia_smi_log/gpu')
    foreach ($gpu in $gpuNodes) {
        if ($null -eq $gpu) { continue }
        $procs = New-Object System.Collections.ArrayList
        $procNodes = $gpu.SelectNodes('processes/process_info')
        foreach ($pi in $procNodes) {
            $pidText = & $getNodeText $pi @('pid')
            $pidInt = 0
            [void][int]::TryParse($pidText, [ref]$pidInt)
            $vram = & $parseNum (& $getNodeText $pi @('used_memory'))
            [void]$procs.Add([ordered]@{
                pid        = $pidInt
                name       = & $getNodeText $pi @('process_name')
                type       = & $getNodeText $pi @('type')
                usedVramMb = if ($null -ne $vram) { [int][math]::Round($vram) } else { $null }
            })
        }
        $eventNode = $gpu.SelectSingleNode('clocks_event_reasons')
        if ($null -eq $eventNode) { $eventNode = $gpu.SelectSingleNode('clocks_throttle_reasons') }
        $activeReasons = New-Object System.Collections.ArrayList
        if ($null -ne $eventNode) {
            foreach ($child in $eventNode.ChildNodes) {
                if ($child.InnerText -eq 'Active') {
                    [void]$activeReasons.Add($child.Name)
                }
            }
        }
        [void]$gpus.Add([ordered]@{
            index            = $idx
            name             = & $getNodeText $gpu @('product_name')
            utilPct          = & $parseNum (& $getNodeText $gpu @('utilization/gpu_util'))
            vramTotalMb      = & $parseNum (& $getNodeText $gpu @('fb_memory_usage/total'))
            vramUsedMb       = & $parseNum (& $getNodeText $gpu @('fb_memory_usage/used'))
            vramFreeMb       = & $parseNum (& $getNodeText $gpu @('fb_memory_usage/free'))
            powerDrawW       = & $parseNum (& $getNodeText $gpu @('gpu_power_readings/instant_power_draw', 'gpu_power_readings/average_power_draw', 'gpu_power_readings/power_draw', 'power_readings/power_draw'))
            powerLimitW      = & $parseNum (& $getNodeText $gpu @('gpu_power_readings/current_power_limit', 'gpu_power_readings/power_limit', 'power_readings/power_limit'))
            graphicsClockMhz = & $parseNum (& $getNodeText $gpu @('clocks/graphics_clock'))
            memClockMhz      = & $parseNum (& $getNodeText $gpu @('clocks/mem_clock'))
            tempC            = & $parseNum (& $getNodeText $gpu @('temperature/gpu_temp'))
            eventReasons     = if ($activeReasons.Count -gt 0) { ($activeReasons.ToArray() -join ',') } else { 'None' }
            clients          = @($procs.ToArray())
        })
        $idx++
    }
    return @($gpus.ToArray())
}

function Merge-SecEditPrivilegeLine {
    param(
        [Parameter(Mandatory = $true)][string]$InfContent,
        [Parameter(Mandatory = $true)][string]$PrivilegeName,
        [Parameter(Mandatory = $true)][string]$Sid,
        [Parameter(Mandatory = $true)][ValidateSet('Add', 'Remove')][string]$Mode
    )
    $token = if ($Sid.StartsWith('*')) { $Sid } else { "*$Sid" }
    $lines = New-Object System.Collections.ArrayList
    foreach ($l in ($InfContent -split "`r?`n")) { [void]$lines.Add($l) }

    $foundIdx = -1
    $privSectionIdx = -1
    for ($i = 0; $i -lt $lines.Count; $i++) {
        $line = [string]$lines[$i]
        if ($line.Trim() -ieq '[Privilege Rights]') { $privSectionIdx = $i }
        if ($line -match "^\s*$([regex]::Escape($PrivilegeName))\s*=\s*(.*)$") {
            $foundIdx = $i
            break
        }
    }

    $changed = $false
    if ($foundIdx -ge 0) {
        $rhs = ([string]$lines[$foundIdx] -split '=', 2)[1].Trim()
        $entries = New-Object System.Collections.ArrayList
        foreach ($e in ($rhs -split ',')) {
            $t = $e.Trim()
            if ($t) { [void]$entries.Add($t) }
        }
        $exists = $false
        for ($j = 0; $j -lt $entries.Count; $j++) {
            if ([string]$entries[$j] -ieq $token) { $exists = $true; break }
        }
        if ($Mode -eq 'Add' -and -not $exists) {
            [void]$entries.Add($token)
            $lines[$foundIdx] = "$PrivilegeName = $($entries -join ',')"
            $changed = $true
        } elseif ($Mode -eq 'Remove' -and $exists) {
            $kept = @($entries | Where-Object { $_ -ine $token })
            if ($kept.Count -gt 0) {
                $lines[$foundIdx] = "$PrivilegeName = $($kept -join ',')"
            } else {
                $lines.RemoveAt($foundIdx)
            }
            $changed = $true
        }
    } elseif ($Mode -eq 'Add') {
        if ($privSectionIdx -ge 0) {
            $lines.Insert($privSectionIdx + 1, "$PrivilegeName = $token")
        } else {
            [void]$lines.Add('[Privilege Rights]')
            [void]$lines.Add("$PrivilegeName = $token")
        }
        $changed = $true
    }

    return [pscustomobject]@{
        Changed = $changed
        Content = ($lines -join "`r`n")
    }
}

# --- Write-Once Baseline Snapshot ---

function Get-BaselineSnapshotPath {
    param([Parameter(Mandatory = $true)][string]$StateDir)
    return (Join-Path $StateDir 'baseline-snapshot.json')
}

function Read-BaselineSnapshot {
    param([Parameter(Mandatory = $true)][string]$StateDir)
    $p = Get-BaselineSnapshotPath -StateDir $StateDir
    $existing = Read-JsonHashtable -Path $p
    if ($null -ne $existing) { return $existing }
    return [ordered]@{
        schemaVersion           = $script:SchemaVersion
        capturedAtUtc           = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
        machineName             = $env:COMPUTERNAME
        osBuild                 = [string][System.Environment]::OSVersion.Version.Build
        power                   = [ordered]@{}
        win32PrioritySeparation = $null
        services                = [ordered]@{}
        scheduledTasks          = [ordered]@{}
        startupRun              = [ordered]@{}
        startupQuarantine       = @()
        defenderAdded           = [ordered]@{ paths = @(); processes = @() }
        firewallRulesAdded      = @()
        kernelMemory            = [ordered]@{}
    }
}

function Save-BaselineKeyOnce {
    param(
        [Parameter(Mandatory = $true)][System.Collections.IDictionary]$Baseline,
        [Parameter(Mandatory = $true)][string[]]$PathSegments,
        $Value
    )
    if ($PathSegments.Count -lt 1) { throw 'PathSegments must be non-empty.' }
    $cursor = $Baseline
    for ($i = 0; $i -lt $PathSegments.Count - 1; $i++) {
        $seg = $PathSegments[$i]
        if (-not $cursor.Contains($seg) -or -not ($cursor[$seg] -is [System.Collections.IDictionary])) {
            $cursor[$seg] = [ordered]@{}
        }
        $cursor = $cursor[$seg]
    }
    $leaf = $PathSegments[$PathSegments.Count - 1]
    if ($cursor.Contains($leaf) -and $null -ne $cursor[$leaf]) {
        return $false
    }
    $cursor[$leaf] = $Value
    return $true
}

function Write-BaselineSnapshot {
    param(
        [Parameter(Mandatory = $true)][string]$StateDir,
        [Parameter(Mandatory = $true)][System.Collections.IDictionary]$Baseline
    )
    $p = Get-BaselineSnapshotPath -StateDir $StateDir
    Write-AtomicJson -Path $p -Object $Baseline
}

# --- Single-Writer Lock ---

function Enter-ServerModeLock {
    param(
        [Parameter(Mandatory = $true)][string]$StateDir,
        [int]$TimeoutMs = 15000,
        [string]$MutexName = 'Global\LocalAideServerModeLock'
    )
    if (-not (Test-Path -LiteralPath $StateDir)) {
        New-Item -ItemType Directory -Path $StateDir -Force | Out-Null
    }
    $mutex = $null
    $acquired = $false
    try {
        $mutex = New-Object System.Threading.Mutex($false, $MutexName)
    } catch {
        $mutex = New-Object System.Threading.Mutex($false, ($MutexName -replace '^Global\\', 'Local\'))
    }
    try {
        $acquired = $mutex.WaitOne($TimeoutMs)
    } catch [System.Threading.AbandonedMutexException] {
        $acquired = $true
    }
    if (-not $acquired) {
        $mutex.Dispose()
        throw "Timed out waiting for Server Mode lock ($MutexName)."
    }

    # Clear stale in-progress marker if owner PID died
    $inProgPath = Join-Path $StateDir 'operation-in-progress.json'
    if (Test-Path -LiteralPath $inProgPath) {
        $prev = Read-JsonHashtable -Path $inProgPath
        if ($prev -and $prev.Contains('pid')) {
            $ownerAlive = $null -ne (Get-Process -Id ([int]$prev['pid']) -ErrorAction SilentlyContinue)
            if (-not $ownerAlive) {
                Remove-Item -LiteralPath $inProgPath -Force -ErrorAction SilentlyContinue
            }
        }
    }

    Write-AtomicJson -Path $inProgPath -Object ([ordered]@{
        pid        = $PID
        startedUtc = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
    })

    return [pscustomobject]@{
        Mutex      = $mutex
        InProgPath = $inProgPath
    }
}

function Exit-ServerModeLock {
    param($LockHandle)
    if ($null -eq $LockHandle) { return }
    try {
        if ($LockHandle.InProgPath -and (Test-Path -LiteralPath $LockHandle.InProgPath)) {
            Remove-Item -LiteralPath $LockHandle.InProgPath -Force -ErrorAction SilentlyContinue
        }
    } catch {}
    try {
        if ($LockHandle.Mutex) {
            try { $LockHandle.Mutex.ReleaseMutex() } catch {}
            $LockHandle.Mutex.Dispose()
        }
    } catch {}
}

function Parse-NvidiaSmiVramUsedMb {
    param([string]$CsvOutput)
    if ([string]::IsNullOrWhiteSpace($CsvOutput)) { return $null }
    $total = 0.0
    $found = $false
    foreach ($line in ($CsvOutput -split "`r?`n")) {
        $trimmed = $line.Trim()
        if ([string]::IsNullOrWhiteSpace($trimmed)) { continue }
        if ($trimmed -match '([0-9]+(?:\.[0-9]+)?)') {
            $total += [double]$Matches[1]
            $found = $true
        }
    }
    if (-not $found) { return $null }
    return [math]::Round($total, 2)
}

function Get-ActivePowerPlanName {
    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $out = & powercfg /getactivescheme 2>&1
        $text = (($out | ForEach-Object { [string]$_ }) -join "`n")
        $parsed = Parse-PowerCfgActiveGuid -PowerCfgText $text
        if ($null -eq $parsed) {
            $listOut = & powercfg /list 2>&1
            $listText = (($listOut | ForEach-Object { [string]$_ }) -join "`n")
            $parsed = Parse-PowerCfgActiveGuid -PowerCfgText $listText
        }
        if ($null -ne $parsed) {
            if (-not [string]::IsNullOrWhiteSpace($parsed.Name)) { return [string]$parsed.Name }
            if (-not [string]::IsNullOrWhiteSpace($parsed.Guid)) { return [string]$parsed.Guid }
        }
    } catch {
    } finally {
        $ErrorActionPreference = $prev
    }
    return 'Unknown'
}

function Get-SystemMetricsSnapshot {
    $ramTotalMb = 0.0
    $ramFreeMb = 0.0
    $ramUsedMb = 0.0
    try {
        $os = Get-CimInstance -ClassName Win32_OperatingSystem -ErrorAction Stop
        $ramTotalMb = [math]::Round(([double]$os.TotalVisibleMemorySize) / 1024.0, 2)
        $ramFreeMb = [math]::Round(([double]$os.FreePhysicalMemory) / 1024.0, 2)
        $ramUsedMb = [math]::Round([math]::Max(0.0, $ramTotalMb - $ramFreeMb), 2)
    } catch {}

    $cpuPct = 0.0
    try {
        $cpu = Get-CimInstance -ClassName Win32_PerfFormattedData_PerfOS_Processor -Filter "Name='_Total'" -ErrorAction Stop | Select-Object -First 1
        if ($null -ne $cpu -and $null -ne $cpu.PercentProcessorTime) {
            $cpuPct = [math]::Round([double]$cpu.PercentProcessorTime, 2)
        }
    } catch {}

    $gpuVramUsedMb = $null
    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $nvCmd = Get-Command nvidia-smi -ErrorAction SilentlyContinue
        if ($null -ne $nvCmd) {
            $nvOut = & $nvCmd.Source --query-gpu=memory.used --format=csv,noheader,nounits 2>$null
            if ($LASTEXITCODE -eq 0 -and $null -ne $nvOut) {
                $gpuVramUsedMb = Parse-NvidiaSmiVramUsedMb -CsvOutput ((@($nvOut) | ForEach-Object { [string]$_ }) -join "`n")
            }
        }
    } catch {
    } finally {
        $ErrorActionPreference = $prev
    }

    $powerPlan = Get-ActivePowerPlanName
    return [ordered]@{
        ramTotalMb      = $ramTotalMb
        ramFreeMb       = $ramFreeMb
        ramUsedMb       = $ramUsedMb
        cpuPct          = $cpuPct
        gpuVramUsedMb   = $gpuVramUsedMb
        activePowerPlan = $powerPlan
        capturedAtUtc   = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
    }
}

function New-ServerModeMetricsDelta {
    param(
        [Parameter(Mandatory = $true)][System.Collections.IDictionary]$Before,
        [Parameter(Mandatory = $true)][System.Collections.IDictionary]$After,
        [int]$ProcessesTrimmedCount = 0,
        [int]$ServicesSuspendedCount = 0
    )
    $bRam = if ($Before.Contains('ramUsedMb') -and $null -ne $Before['ramUsedMb']) { [double]$Before['ramUsedMb'] } else { 0.0 }
    $aRam = if ($After.Contains('ramUsedMb') -and $null -ne $After['ramUsedMb']) { [double]$After['ramUsedMb'] } else { 0.0 }
    $ramReclaimed = [math]::Round($bRam - $aRam, 2)

    $bCpu = if ($Before.Contains('cpuPct') -and $null -ne $Before['cpuPct']) { [double]$Before['cpuPct'] } else { 0.0 }
    $aCpu = if ($After.Contains('cpuPct') -and $null -ne $After['cpuPct']) { [double]$After['cpuPct'] } else { 0.0 }
    $cpuDelta = [math]::Round($aCpu - $bCpu, 2)

    $bVram = if ($Before.Contains('gpuVramUsedMb') -and $null -ne $Before['gpuVramUsedMb']) { [double]$Before['gpuVramUsedMb'] } else { $null }
    $aVram = if ($After.Contains('gpuVramUsedMb') -and $null -ne $After['gpuVramUsedMb']) { [double]$After['gpuVramUsedMb'] } else { $null }
    $vramFreed = if ($null -ne $bVram -and $null -ne $aVram) { [math]::Round($bVram - $aVram, 2) } else { 0.0 }

    $plan = if ($After.Contains('activePowerPlan') -and -not [string]::IsNullOrWhiteSpace([string]$After['activePowerPlan'])) {
        [string]$After['activePowerPlan']
    } else {
        'Unknown'
    }

    return [ordered]@{
        beforeRamUsedMb        = [math]::Round($bRam, 2)
        afterRamUsedMb         = [math]::Round($aRam, 2)
        ramReclaimedMb         = $ramReclaimed
        beforeCpuPct           = [math]::Round($bCpu, 2)
        afterCpuPct            = [math]::Round($aCpu, 2)
        cpuDeltaPct            = $cpuDelta
        beforeGpuVramUsedMb    = $bVram
        afterGpuVramUsedMb     = $aVram
        gpuVramFreedMb         = $vramFreed
        processesTrimmedCount  = [int]$ProcessesTrimmedCount
        servicesSuspendedCount = [int]$ServicesSuspendedCount
        activePowerPlan        = $plan
        capturedAtUtc          = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
    }
}

# --- 8-State Machine & Boot-ID Reconciliation ---

function New-DefaultServerModeState {
    param([string]$CurrentBootIdUtc)
    $emptyMetrics = [ordered]@{
        beforeRamUsedMb        = 0.0
        afterRamUsedMb         = 0.0
        ramReclaimedMb         = 0.0
        beforeCpuPct           = 0.0
        afterCpuPct            = 0.0
        cpuDeltaPct            = 0.0
        beforeGpuVramUsedMb    = $null
        afterGpuVramUsedMb     = $null
        gpuVramFreedMb         = 0.0
        processesTrimmedCount  = 0
        servicesSuspendedCount = 0
        activePowerPlan        = 'Unknown'
    }
    return [ordered]@{
        schemaVersion          = $script:SchemaVersion
        phase                  = 'NormalDesktop'
        enabled                = $false
        activeProfile          = $null
        bootTierApplied        = $false
        rebootPending          = $false
        rebootReasons          = @()
        appliedAtUtc           = $null
        appliedAtBootUtc       = $CurrentBootIdUtc
        restoredAtUtc          = $null
        restoredAtBootUtc      = $null
        lastUpdatedUtc         = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
        machineName            = $env:COMPUTERNAME
        helperInstalled        = $false
        failedModules          = @()
        moduleResults          = [ordered]@{}
        reclaimed              = $emptyMetrics
        metrics                = $emptyMetrics
        beforeRamUsedMb        = 0.0
        afterRamUsedMb         = 0.0
        ramReclaimedMb         = 0.0
        cpuDeltaPct            = 0.0
        gpuVramFreedMb         = 0.0
        processesTrimmedCount  = 0
        servicesSuspendedCount = 0
        activePowerPlan        = 'Unknown'
        summary                = [ordered]@{
            ramFreedMb              = 0.0
            beforeRamUsedMb         = 0.0
            afterRamUsedMb          = 0.0
            ramReclaimedMb          = 0.0
            cpuDeltaPct             = 0.0
            gpuVramFreedMb          = 0.0
            processesTrimmedCount   = 0
            servicesSuspendedCount  = 0
            activePowerPlan         = 'Unknown'
            servicesModified        = 0
            tasksDisabled           = 0
            defenderExclusionsAdded = 0
        }
    }
}

function Resolve-ReconciledState {
    param(
        [Parameter(Mandatory = $true)][System.Collections.IDictionary]$State,
        [Parameter(Mandatory = $true)][string]$CurrentBootIdUtc,
        [System.Collections.IDictionary]$KernelLiveCheck
    )
    $copy = ConvertTo-HashtableDeep $State
    $phase = [string]$copy['phase']

    if ($phase -eq 'ServerModeDedicatedAI_RebootPending') {
        $appliedBoot = [string]$copy['appliedAtBootUtc']
        if (-not [string]::IsNullOrWhiteSpace($appliedBoot) -and $appliedBoot -ne $CurrentBootIdUtc) {
            $kernelOk = $true
            $reasons = @()
            if ($null -ne $KernelLiveCheck) {
                $requireVbsZero = ($KernelLiveCheck.Contains('disableHypervisorLaunch') -and [bool]$KernelLiveCheck['disableHypervisorLaunch'])
                if ($requireVbsZero -and $KernelLiveCheck.Contains('vbsStatus') -and [int]$KernelLiveCheck['vbsStatus'] -ne 0) {
                    $kernelOk = $false
                    $reasons += "VBS still active after reboot (status=$($KernelLiveCheck['vbsStatus']); check UEFI Lock)"
                } elseif ($KernelLiveCheck.Contains('hvciRunning') -and [bool]$KernelLiveCheck['hvciRunning']) {
                    $kernelOk = $false
                    $reasons += 'HVCI (Memory Integrity) still running after reboot (check UEFI Lock)'
                }
                if ($KernelLiveCheck.Contains('memoryCompression') -and [bool]$KernelLiveCheck['memoryCompression']) {
                    $kernelOk = $false
                    $reasons += 'MemoryCompression still True after reboot'
                }
            }
            if ($kernelOk) {
                $copy['phase'] = 'ServerModeDedicatedAI_Active'
                $copy['enabled'] = $true
                $copy['rebootPending'] = $false
                $copy['rebootReasons'] = @()
                $copy['failedModules'] = @()
            } else {
                $copy['phase'] = 'Degraded'
                $copy['enabled'] = $true
                $copy['rebootPending'] = $false
                $copy['rebootReasons'] = @()
                $copy['failedModules'] = @($reasons)
            }
            $copy['lastUpdatedUtc'] = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
        }
    } elseif ($phase -eq 'NormalDesktop_RebootPending') {
        $restoredBoot = [string]$copy['restoredAtBootUtc']
        if (-not [string]::IsNullOrWhiteSpace($restoredBoot) -and $restoredBoot -ne $CurrentBootIdUtc) {
            $copy['phase'] = 'NormalDesktop'
            $copy['enabled'] = $false
            $copy['activeProfile'] = $null
            $copy['bootTierApplied'] = $false
            $copy['rebootPending'] = $false
            $copy['rebootReasons'] = @()
            $copy['lastUpdatedUtc'] = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
        }
    }

    return $copy
}

Export-ModuleMember -Function @(
    'Test-ServerModeAdmin',
    'Get-OfloConfigPath',
    'Test-OfloHostRole',
    'Test-ServerModeHostAllowed',
    'Get-ServerModeDefaultPaths',
    'ConvertTo-HashtableDeep',
    'Write-AtomicJson',
    'Read-JsonHashtable',
    'Get-FileSha256Hex',
    'Get-CurrentBootIdUtc',
    'Get-DefaultServerModeConfig',
    'Test-SafeNamePattern',
    'Test-ValidDefenderPath',
    'Test-ValidDefenderProcess',
    'Merge-UniqueStringArray',
    'Import-ServerModeConfig',
    'Test-ProtectedProcess',
    'Test-ProtectedService',
    'Test-ProtectedTask',
    'Test-ProtectedWebView2',
    'Test-IdleRunawayTerminal',
    'Parse-PowerCfgActiveGuid',
    'Parse-PowerCfgAcIndex',
    'Parse-NvidiaSmiXml',
    'Parse-NvidiaSmiVramUsedMb',
    'Get-ActivePowerPlanName',
    'Get-SystemMetricsSnapshot',
    'New-ServerModeMetricsDelta',
    'Merge-SecEditPrivilegeLine',
    'Get-BaselineSnapshotPath',
    'Read-BaselineSnapshot',
    'Save-BaselineKeyOnce',
    'Write-BaselineSnapshot',
    'Enter-ServerModeLock',
    'Exit-ServerModeLock',
    'New-DefaultServerModeState',
    'Resolve-ReconciledState'
)
