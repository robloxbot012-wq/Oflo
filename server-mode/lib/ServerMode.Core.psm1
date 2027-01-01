#Requires -Version 5.1
Set-StrictMode -Version Latest

# Core pure-PowerShell 5.1+ domain module for JStack/server-mode.
# Owns: config loading & boundary validation, allowlist guards, pure OS output parsers,
# atomic UTF-8 JSON I/O, write-once baseline snapshots, single-writer lock, and 8-state reconciler.

$script:SchemaVersion = 2
$script:ValidPhases = @(
    'NormalDesktop',
    'Applying',
    'ServerModeLow',
    'ServerModeMedium',
    'ServerModeAggressive',
    'ServerModeSafe',
    'ServerModeDedicatedAI_RebootPending',
    'ServerModeDedicatedAI_Active',
    'Restoring',
    'NormalDesktop_RebootPending',
    'Degraded'
)
$script:ValidLevels = @('Low', 'Medium', 'Aggressive')
$script:ValidProfiles = @('Safe', 'DedicatedAI')
$script:ForbiddenDefenderExes = @('node.exe', 'powershell.exe', 'pwsh.exe', 'cmd.exe', 'python.exe', 'pythonw.exe', 'wscript.exe', 'cscript.exe', 'explorer.exe')

$script:CoreProtectedProcesses = @(
    'System', 'Idle', 'Registry', 'smss', 'csrss', 'wininit', 'winlogon', 'services', 'lsass',
    'svchost', 'dwm', 'explorer', 'sihost', 'ShellHost', 'ShellExperienceHost',
    'StartMenuExperienceHost', 'TextInputHost', 'RuntimeBroker',
    'taskhostw', 'conhost', 'OpenConsole', 'powershell', 'pwsh', 'cmd',
    'sshd', 'ssh-agent', 'wireguard',
    'Oflo', 'oflo-engine', 'oflo-rpc', 'jstack-router', 'jstack-fast', 'oflo-mcp', 'oflo-verifyd',
    'FanControl', 'NVDisplay.Container'
)

$script:ClusterApplianceSweepProcesses = @(
    'chrome', 'msedge', 'firefox', 'brave', 'opera',
    'discord', 'steam', 'steamwebhelper', 'epicgameslauncher', 'spotify',
    'ms-teams', 'teams', 'onedrive', 'widgets', 'widgetservice',
    'wallpaper32', 'wallpaper64', 'icue', 'lghub', 'armourycrate',
    'nzxt_cam', 'razercentral'
)

$script:TrainingCommandLinePatterns = @(
    '\b(train|finetune|fine_tune|qlora|lora|grpo|sft|dpo|unsloth|axolotl|accelerate|deepspeed)\b',
    '(?i)(pytorch|torchrun|transformers|trl|peft|vllm|jupyter)'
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

function Ensure-ServerModeNativeApi {
    if (-not ('ServerModeNativeApi' -as [type])) {
        $sig = @'
using System;
using System.Runtime.InteropServices;
using System.Security.Principal;
using System.Text;

public static class ServerModeNativeApi {
    [StructLayout(LayoutKind.Sequential)]
    public struct MEMORYSTATUSEX {
        public uint dwLength;
        public uint dwMemoryLoad;
        public ulong ullTotalPhys;
        public ulong ullAvailPhys;
        public ulong ullTotalPageFile;
        public ulong ullAvailPageFile;
        public ulong ullTotalVirtual;
        public ulong ullAvailVirtual;
        public ulong ullAvailExtendedVirtual;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct SYSTEM_TIMEOFDAY_INFORMATION {
        public long BootTime;
        public long CurrentTime;
        public long TimeZoneBias;
        public uint TimeZoneId;
        public uint Reserved;
        public ulong BootTimeBias;
        public ulong SleepTimeBias;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct LUID {
        public uint LowPart;
        public int HighPart;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct LUID_AND_ATTRIBUTES {
        public LUID Luid;
        public uint Attributes;
    }

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static extern bool GlobalMemoryStatusEx(ref MEMORYSTATUSEX lpBuffer);

    [DllImport("kernel32.dll")]
    public static extern IntPtr LocalFree(IntPtr hMem);

    [DllImport("ntdll.dll")]
    public static extern int NtQuerySystemInformation(int SystemInformationClass, ref SYSTEM_TIMEOFDAY_INFORMATION info, int infoLength, out int returnLength);

    [DllImport("ntdll.dll")]
    public static extern int NtSetSystemInformation(int SystemInformationClass, IntPtr SystemInformation, int SystemInformationLength);

    [DllImport("psapi.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static extern bool EmptyWorkingSet(IntPtr hProcess);

    [DllImport("powrprof.dll")]
    public static extern uint PowerGetActiveScheme(IntPtr UserRootPowerKey, out IntPtr ActivePolicyGuid);

    [DllImport("powrprof.dll")]
    public static extern uint PowerReadACValueIndex(IntPtr RootPowerKey, ref Guid SchemeGuid, ref Guid SubGroupOfPowerSettingsGuid, ref Guid PowerSettingGuid, out uint AcValueIndex);

    [DllImport("powrprof.dll", CharSet = CharSet.Unicode)]
    public static extern uint PowerReadFriendlyName(IntPtr RootPowerKey, ref Guid SchemeGuid, IntPtr SubGroupOfPowerSettingsGuid, IntPtr PowerSettingGuid, byte[] Buffer, ref uint BufferSize);

    [DllImport("advapi32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static extern bool GetTokenInformation(IntPtr TokenHandle, int TokenInformationClass, IntPtr TokenInformation, uint TokenInformationLength, out uint ReturnLength);

    [DllImport("advapi32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static extern bool LookupPrivilegeName(string lpSystemName, ref LUID lpLuid, StringBuilder lpName, ref uint cchName);

    public static bool GetMemoryBytes(out ulong totalPhys, out ulong availPhys) {
        MEMORYSTATUSEX st = new MEMORYSTATUSEX();
        st.dwLength = (uint)Marshal.SizeOf(typeof(MEMORYSTATUSEX));
        if (GlobalMemoryStatusEx(ref st)) {
            totalPhys = st.ullTotalPhys;
            availPhys = st.ullAvailPhys;
            return true;
        }
        totalPhys = 0;
        availPhys = 0;
        return false;
    }

    public static long GetBootFileTimeUtc() {
        SYSTEM_TIMEOFDAY_INFORMATION info = new SYSTEM_TIMEOFDAY_INFORMATION();
        int retLen;
        int status = NtQuerySystemInformation(3, ref info, Marshal.SizeOf(typeof(SYSTEM_TIMEOFDAY_INFORMATION)), out retLen);
        if (status != 0) return 0;
        return info.BootTime;
    }

    public static bool HasTokenPrivilege(string privilegeName) {
        if (string.IsNullOrEmpty(privilegeName)) return false;
        using (WindowsIdentity id = WindowsIdentity.GetCurrent()) {
            uint len = 0;
            GetTokenInformation(id.Token, 3, IntPtr.Zero, 0, out len);
            if (len == 0) return false;
            IntPtr buf = Marshal.AllocHGlobal((int)len);
            try {
                if (!GetTokenInformation(id.Token, 3, buf, len, out len)) return false;
                uint count = (uint)Marshal.ReadInt32(buf);
                IntPtr cur = new IntPtr(buf.ToInt64() + 4);
                int structSize = Marshal.SizeOf(typeof(LUID_AND_ATTRIBUTES));
                for (uint i = 0; i < count; i++) {
                    LUID_AND_ATTRIBUTES la = (LUID_AND_ATTRIBUTES)Marshal.PtrToStructure(cur, typeof(LUID_AND_ATTRIBUTES));
                    uint cch = 256;
                    StringBuilder sb = new StringBuilder((int)cch);
                    if (LookupPrivilegeName(null, ref la.Luid, sb, ref cch)) {
                        if (string.Equals(sb.ToString(), privilegeName, StringComparison.OrdinalIgnoreCase)) {
                            return true;
                        }
                    }
                    cur = new IntPtr(cur.ToInt64() + structSize);
                }
                return false;
            } finally {
                Marshal.FreeHGlobal(buf);
            }
        }
    }

    public static Guid GetActivePowerSchemeGuid() {
        IntPtr ptr;
        if (PowerGetActiveScheme(IntPtr.Zero, out ptr) != 0 || ptr == IntPtr.Zero) return Guid.Empty;
        try {
            return (Guid)Marshal.PtrToStructure(ptr, typeof(Guid));
        } finally {
            LocalFree(ptr);
        }
    }

    public static string GetPowerSchemeFriendlyName(Guid scheme) {
        if (scheme == Guid.Empty) return "";
        uint size = 0;
        uint rc = PowerReadFriendlyName(IntPtr.Zero, ref scheme, IntPtr.Zero, IntPtr.Zero, null, ref size);
        if ((rc != 0 && rc != 234) || size == 0) return "";
        byte[] buf = new byte[size];
        if (PowerReadFriendlyName(IntPtr.Zero, ref scheme, IntPtr.Zero, IntPtr.Zero, buf, ref size) != 0) return "";
        return Encoding.Unicode.GetString(buf, 0, (int)size).TrimEnd('\0');
    }

    public static object ReadPowerAcIndex(Guid scheme, string subGuid, string settingGuid) {
        if (scheme == Guid.Empty) return null;
        Guid sg = new Guid(subGuid);
        Guid pg = new Guid(settingGuid);
        uint val;
        if (PowerReadACValueIndex(IntPtr.Zero, ref scheme, ref sg, ref pg, out val) != 0) return null;
        return (int)val;
    }
}
'@
        $loaded = $false
        try {
            $sha = [System.Security.Cryptography.SHA256]::Create()
            try {
                $hashBytes = $sha.ComputeHash([System.Text.Encoding]::UTF8.GetBytes($sig))
            } finally {
                $sha.Dispose()
            }
            $hashHex = ([BitConverter]::ToString($hashBytes) -replace '-', '').Substring(0, 12).ToLowerInvariant()
            $cacheDir = Join-Path ([System.IO.Path]::GetTempPath()) 'jstack-server-mode-cache'
            $dllPath = Join-Path $cacheDir "ServerModeNativeApi-$hashHex.dll"
            if (Test-Path -LiteralPath $dllPath) {
                [void][System.Reflection.Assembly]::LoadFrom($dllPath)
                $loaded = ($null -ne ('ServerModeNativeApi' -as [type]))
            }
            if (-not $loaded) {
                if (-not (Test-Path -LiteralPath $cacheDir)) {
                    New-Item -ItemType Directory -Path $cacheDir -Force | Out-Null
                }
                $tmpDll = Join-Path $cacheDir ("ServerModeNativeApi-$hashHex.$PID.tmp.dll")
                try {
                    Add-Type -TypeDefinition $sig -Language CSharp -OutputAssembly $tmpDll -ErrorAction Stop
                    if (-not (Test-Path -LiteralPath $dllPath)) {
                        try { [System.IO.File]::Move($tmpDll, $dllPath) } catch {}
                    }
                    $loadTarget = if (Test-Path -LiteralPath $dllPath) { $dllPath } else { $tmpDll }
                    [void][System.Reflection.Assembly]::LoadFrom($loadTarget)
                    $loaded = ($null -ne ('ServerModeNativeApi' -as [type]))
                } finally {
                    if ((Test-Path -LiteralPath $tmpDll) -and (Test-Path -LiteralPath $dllPath)) {
                        Remove-Item -LiteralPath $tmpDll -Force -ErrorAction SilentlyContinue
                    }
                }
            }
        } catch {
            $loaded = $false
        }
        if (-not $loaded -and -not ('ServerModeNativeApi' -as [type])) {
            Add-Type -TypeDefinition $sig -Language CSharp -ErrorAction Stop
        }
    }
}

function Get-PhysicalMemorySnapshot {
    param([int]$Decimals = 2)
    try {
        Ensure-ServerModeNativeApi
        [uint64]$totalBytes = 0
        [uint64]$availBytes = 0
        if ([ServerModeNativeApi]::GetMemoryBytes([ref]$totalBytes, [ref]$availBytes)) {
            $totalMb = [math]::Round(([double]$totalBytes) / 1048576.0, $Decimals)
            $freeMb = [math]::Round(([double]$availBytes) / 1048576.0, $Decimals)
            $usedMb = [math]::Round([math]::Max(0.0, $totalMb - $freeMb), $Decimals)
            $usedPct = if ($totalMb -gt 0) { [math]::Round(($usedMb / $totalMb) * 100.0, 1) } else { 0.0 }
            return [ordered]@{
                totalMb = $totalMb
                freeMb  = $freeMb
                usedMb  = $usedMb
                usedPct = $usedPct
            }
        }
    } catch {}

    # Fallback to CIM only if native API failed
    $os = Get-CimInstance -ClassName Win32_OperatingSystem -ErrorAction Stop
    $totalMb = [math]::Round(([double]$os.TotalVisibleMemorySize) / 1024.0, $Decimals)
    $freeMb = [math]::Round(([double]$os.FreePhysicalMemory) / 1024.0, $Decimals)
    $usedMb = [math]::Round([math]::Max(0.0, $totalMb - $freeMb), $Decimals)
    $usedPct = if ($totalMb -gt 0) { [math]::Round(($usedMb / $totalMb) * 100.0, 1) } else { 0.0 }
    return [ordered]@{
        totalMb = $totalMb
        freeMb  = $freeMb
        usedMb  = $usedMb
        usedPct = $usedPct
    }
}

function Test-CurrentTokenPrivilege {
    param([Parameter(Mandatory = $true)][string]$PrivilegeName)
    try {
        Ensure-ServerModeNativeApi
        return [bool][ServerModeNativeApi]::HasTokenPrivilege($PrivilegeName)
    } catch {
        try {
            $privOut = (& whoami /priv 2>&1) -join "`n"
            return ($privOut -match [regex]::Escape($PrivilegeName))
        } catch {
            return $false
        }
    }
}

function Get-ActivePowerSchemeSnapshot {
    try {
        Ensure-ServerModeNativeApi
        $schemeGuid = [ServerModeNativeApi]::GetActivePowerSchemeGuid()
        if ($schemeGuid -ne [Guid]::Empty) {
            $name = [ServerModeNativeApi]::GetPowerSchemeFriendlyName($schemeGuid)
            if ([string]::IsNullOrWhiteSpace($name)) { $name = 'Unknown' }
            $subSleep = '238c9fa8-0aad-41ed-83f4-97be242c8f20'
            $subPcie = '501a4d13-42af-4429-9fd1-a8218c268e20'
            $subProc = '54533251-82be-4824-96c1-47b60b740d00'
            return [ordered]@{
                activeSchemeGuid = $schemeGuid.ToString().ToLowerInvariant()
                activeSchemeName = $name
                acSleepSec       = [ServerModeNativeApi]::ReadPowerAcIndex($schemeGuid, $subSleep, '29f6c1db-86da-48c5-9fdb-f2b67b1f44da')
                acHibernateSec   = [ServerModeNativeApi]::ReadPowerAcIndex($schemeGuid, $subSleep, '9d7815a6-7ee4-497e-8888-515a05f02364')
                acPcieAspm       = [ServerModeNativeApi]::ReadPowerAcIndex($schemeGuid, $subPcie, 'ee12f906-d277-404b-b6da-e5fa1a576df5')
                acCpuMinCoresPct = [ServerModeNativeApi]::ReadPowerAcIndex($schemeGuid, $subProc, '0cc5b647-c1df-4637-891a-dec35c318583')
                acCpuMinProcPct  = [ServerModeNativeApi]::ReadPowerAcIndex($schemeGuid, $subProc, '893dee8e-2bef-41e0-89c6-b55d0929964c')
            }
        }
    } catch {}

    # Fallback: single powercfg /query SCHEME_CURRENT parsed in memory
    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $raw = ((& powercfg /query SCHEME_CURRENT 2>&1) | ForEach-Object { [string]$_ }) -join "`n"
        $scheme = Parse-PowerCfgActiveGuid -PowerCfgText $raw
        $extractAc = {
            param([string]$Text, [string]$SettingGuid)
            $m = [regex]::Match($Text, "(?is)$([regex]::Escape($SettingGuid)).*?Current AC Power Setting Index:\s*0x([0-9a-fA-F]+)")
            if ($m.Success) { return [Convert]::ToInt32($m.Groups[1].Value, 16) }
            return $null
        }
        return [ordered]@{
            activeSchemeGuid = if ($scheme) { $scheme.Guid } else { $null }
            activeSchemeName = if ($scheme -and -not [string]::IsNullOrWhiteSpace($scheme.Name)) { $scheme.Name } else { 'Unknown' }
            acSleepSec       = & $extractAc $raw '29f6c1db-86da-48c5-9fdb-f2b67b1f44da'
            acHibernateSec   = & $extractAc $raw '9d7815a6-7ee4-497e-8888-515a05f02364'
            acPcieAspm       = & $extractAc $raw 'ee12f906-d277-404b-b6da-e5fa1a576df5'
            acCpuMinCoresPct = & $extractAc $raw '0cc5b647-c1df-4637-891a-dec35c318583'
            acCpuMinProcPct  = & $extractAc $raw '893dee8e-2bef-41e0-89c6-b55d0929964c'
        }
    } catch {
        return [ordered]@{
            activeSchemeGuid = $null
            activeSchemeName = 'Unknown'
            acSleepSec       = $null
            acHibernateSec   = $null
            acPcieAspm       = $null
            acCpuMinCoresPct = $null
            acCpuMinProcPct  = $null
        }
    } finally {
        $ErrorActionPreference = $prev
    }
}

function Get-KernelLiveCheck {
    param([System.Collections.IDictionary]$Config)
    $vbsStatus = $null
    $secServices = @()
    try {
        $dg = Get-CimInstance -ClassName Win32_DeviceGuard -Namespace 'root\Microsoft\Windows\DeviceGuard' -ErrorAction Stop
        if ($null -ne $dg) {
            $vbsStatus = [int]$dg.VirtualizationBasedSecurityStatus
            if ($dg.SecurityServicesRunning) { $secServices = @($dg.SecurityServicesRunning) }
        }
    } catch {}

    $memComp = $null
    $appPrefetch = $null
    $appPreLaunch = $null
    try {
        $mm = Get-CimInstance -Namespace 'root\Microsoft\Windows\PS_MMAgent' -ClassName PS_MMAgent -ErrorAction Stop | Select-Object -First 1
        if ($null -ne $mm) {
            $memComp = [bool]$mm.MemoryCompression
            $appPrefetch = [bool]$mm.ApplicationLaunchPrefetching
            $appPreLaunch = [bool]$mm.ApplicationPreLaunch
        }
    } catch {
        try {
            if (Get-Command Get-MMAgent -ErrorAction SilentlyContinue) {
                $mm = Get-MMAgent -ErrorAction Stop
                $memComp = [bool]$mm.MemoryCompression
                $appPrefetch = [bool]$mm.ApplicationLaunchPrefetching
                $appPreLaunch = [bool]$mm.ApplicationPreLaunch
            }
        } catch {}
    }

    $hasLockPriv = Test-CurrentTokenPrivilege -PrivilegeName 'SeLockMemoryPrivilege'
    $disableHyper = ($null -ne $Config -and $Config.Contains('disableHypervisorLaunch') -and (ConvertTo-ConfigBool $Config['disableHypervisorLaunch']))

    return [ordered]@{
        vbsStatus                    = $vbsStatus
        hvciRunning                  = ($secServices -contains 2)
        disableHypervisorLaunch      = $disableHyper
        memoryCompression            = $memComp
        applicationLaunchPrefetching = $appPrefetch
        applicationPreLaunch         = $appPreLaunch
        hasLockMemoryPrivilege       = $hasLockPriv
    }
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
    $bytes = $utf8NoBom.GetBytes($json)
    $tmpPath = "$Path.$PID.$([Guid]::NewGuid().ToString('N').Substring(0,8)).tmp"
    $bakPath = "$Path.bak"

    try {
        $fs = New-Object System.IO.FileStream(
            $tmpPath,
            [System.IO.FileMode]::CreateNew,
            [System.IO.FileAccess]::Write,
            [System.IO.FileShare]::None,
            4096,
            [System.IO.FileOptions]::WriteThrough
        )
        try {
            $fs.Write($bytes, 0, $bytes.Length)
            $fs.Flush($true)
        } finally {
            $fs.Dispose()
        }

        $targetExists = Test-Path -LiteralPath $Path
        $existingValid = $false
        if ($targetExists) {
            try {
                $existingRaw = [System.IO.File]::ReadAllText($Path, [System.Text.Encoding]::UTF8)
                if (-not [string]::IsNullOrWhiteSpace($existingRaw)) {
                    $null = $existingRaw | ConvertFrom-Json
                    $existingValid = $true
                }
            } catch {
                $existingValid = $false
            }
        }

        $retryDelaysMs = @(50, 100, 150)
        $replaced = $false
        $lastErr = $null
        for ($attempt = 0; $attempt -lt $retryDelaysMs.Count; $attempt++) {
            try {
                if (Test-Path -LiteralPath $Path) {
                    $backupTarget = if ($existingValid) { $bakPath } else { $null }
                    [System.IO.File]::Replace($tmpPath, $Path, $backupTarget, $true)
                } else {
                    [System.IO.File]::Move($tmpPath, $Path)
                }
                $replaced = $true
                break
            } catch {
                $lastErr = $_
                if ($attempt -lt ($retryDelaysMs.Count - 1)) {
                    Start-Sleep -Milliseconds $retryDelaysMs[$attempt]
                }
            }
        }

        if (-not $replaced) {
            try {
                Move-Item -LiteralPath $tmpPath -Destination $Path -Force -ErrorAction Stop
            } catch {
                if ($null -ne $lastErr) { throw $lastErr }
                throw
            }
        }
    } finally {
        if (Test-Path -LiteralPath $tmpPath) {
            Remove-Item -LiteralPath $tmpPath -Force -ErrorAction SilentlyContinue
        }
    }
}

function ConvertTo-ConfigBool {
    param($Value)
    if ($null -eq $Value) { return $false }
    if ($Value -is [bool]) { return [bool]$Value }
    if ($Value -is [byte] -or $Value -is [int16] -or $Value -is [int] -or $Value -is [long] -or $Value -is [decimal] -or $Value -is [double] -or $Value -is [single]) {
        return ([double]$Value -ne 0)
    }
    $text = ([string]$Value).Trim()
    if ([string]::IsNullOrWhiteSpace($text)) { return $false }
    switch -Regex ($text.ToLowerInvariant()) {
        '^(1|true|yes|on)$' { return $true }
        '^(0|false|no|off)$' { return $false }
        default { return $false }
    }
}

function Read-JsonHashtable {
    param([Parameter(Mandatory = $true)][string]$Path)
    $bakPath = "$Path.bak"
    if (Test-Path -LiteralPath $Path) {
        $primaryFailed = $false
        try {
            $raw = [System.IO.File]::ReadAllText($Path, [System.Text.Encoding]::UTF8)
            if ($null -ne $raw) { $raw = $raw.TrimStart([char]0xFEFF) }
            if (-not [string]::IsNullOrWhiteSpace($raw)) {
                $obj = $raw | ConvertFrom-Json
                if ($null -ne $obj) {
                    return ConvertTo-HashtableDeep $obj
                }
            }
            $primaryFailed = $true
        } catch {
            $primaryFailed = $true
        }

        if ($primaryFailed) {
            # Quarantine corrupt or truncated primary JSON (retain at most 3 quarantine files)
            try {
                $stamp = [DateTime]::UtcNow.ToString('yyyyMMddHHmmssfff')
                $corruptPath = "$Path.corrupt.$stamp.json"
                try {
                    [System.IO.File]::Move($Path, $corruptPath)
                } catch {
                    Copy-Item -LiteralPath $Path -Destination $corruptPath -Force -ErrorAction SilentlyContinue
                    Remove-Item -LiteralPath $Path -Force -ErrorAction SilentlyContinue
                }
                $parentDir = Split-Path -Parent $Path
                $leafName = Split-Path -Leaf $Path
                if ($parentDir -and (Test-Path -LiteralPath $parentDir)) {
                    $quarantined = @(Get-ChildItem -LiteralPath $parentDir -Filter "$leafName.corrupt.*.json" -File -ErrorAction SilentlyContinue | Sort-Object LastWriteTimeUtc -Descending)
                    if ($quarantined.Count -gt 3) {
                        for ($q = 3; $q -lt $quarantined.Count; $q++) {
                            Remove-Item -LiteralPath $quarantined[$q].FullName -Force -ErrorAction SilentlyContinue
                        }
                    }
                }
            } catch {}
        }
    }

    # Fall back cleanly to validated .bak if available
    if (Test-Path -LiteralPath $bakPath) {
        try {
            $bakRaw = [System.IO.File]::ReadAllText($bakPath, [System.Text.Encoding]::UTF8)
            if ($null -ne $bakRaw) { $bakRaw = $bakRaw.TrimStart([char]0xFEFF) }
            if (-not [string]::IsNullOrWhiteSpace($bakRaw)) {
                $bakObj = $bakRaw | ConvertFrom-Json
                if ($null -ne $bakObj) {
                    return ConvertTo-HashtableDeep $bakObj
                }
            }
        } catch {}
    }
    return $null
}

function Get-FileSha256Hex {
    param([Parameter(Mandatory = $true)][string]$Path)
    return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Get-CurrentBootIdUtc {
    try {
        Ensure-ServerModeNativeApi
        $ft = [ServerModeNativeApi]::GetBootFileTimeUtc()
        if ($ft -gt 0) {
            return [DateTime]::FromFileTimeUtc($ft).ToString('yyyy-MM-ddTHH:mm:ssZ')
        }
    } catch {}
    try {
        $os = Get-CimInstance -ClassName Win32_OperatingSystem -ErrorAction Stop
        return $os.LastBootUpTime.ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
    } catch {
        return (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
    }
}

function Resolve-ServerModeLevel {
    param(
        [string]$Level,
        [string]$Profile,
        [System.Collections.IDictionary]$Config
    )
    if (-not [string]::IsNullOrWhiteSpace($Level)) {
        switch ($Level.Trim().ToLowerInvariant()) {
            'low'        { return 'Low' }
            'medium'     { return 'Medium' }
            'aggressive' { return 'Aggressive' }
            default      { throw "Invalid -Level '$Level'. Expected Low, Medium, or Aggressive." }
        }
    }
    if (-not [string]::IsNullOrWhiteSpace($Profile)) {
        switch ($Profile.Trim().ToLowerInvariant()) {
            'safe'        { return 'Medium' }
            'dedicatedai' { return 'Aggressive' }
            default       { throw "Invalid -Profile '$Profile'. Expected Safe or DedicatedAI." }
        }
    }
    if ($null -ne $Config) {
        if ($Config.Contains('defaultLevel') -and -not [string]::IsNullOrWhiteSpace([string]$Config['defaultLevel'])) {
            return (Resolve-ServerModeLevel -Level ([string]$Config['defaultLevel']))
        }
        if ($Config.Contains('defaultProfile') -and -not [string]::IsNullOrWhiteSpace([string]$Config['defaultProfile'])) {
            return (Resolve-ServerModeLevel -Profile ([string]$Config['defaultProfile']))
        }
    }
    return 'Medium'
}

function Get-ServerModeLevelPlan {
    param(
        [Parameter(Mandatory = $true)][ValidateSet('Low', 'Medium', 'Aggressive')][string]$Level,
        [Parameter(Mandatory = $true)][System.Collections.IDictionary]$Config,
        [switch]$ClusterAppliance
    )
    $killProcs = New-Object System.Collections.ArrayList
    $stopServices = New-Object System.Collections.ArrayList
    $disableTasks = New-Object System.Collections.ArrayList
    $disableRun = New-Object System.Collections.ArrayList

    # Low tier baseline (always included)
    foreach ($p in @($Config['lowKillProcesses'])) { [void]$killProcs.Add([string]$p) }
    foreach ($s in @($Config['lowDisableServices'])) { [void]$stopServices.Add([string]$s) }
    foreach ($t in @($Config['lowDisableTasks'])) { [void]$disableTasks.Add([string]$t) }
    foreach ($r in @($Config['lowDisableStartupRun'])) { [void]$disableRun.Add([string]$r) }

    $trimWorkingSet = $false
    $standbyPurge = $false
    $tuneScheduler = $false
    $disableStartupBloat = $false
    $allowWslShutdown = $false

    if ($Level -in @('Medium', 'Aggressive')) {
        foreach ($p in @($Config['mediumKillProcesses'])) { [void]$killProcs.Add([string]$p) }
        foreach ($s in @($Config['mediumDisableServices'])) { [void]$stopServices.Add([string]$s) }
        foreach ($t in @($Config['mediumDisableTasks'])) { [void]$disableTasks.Add([string]$t) }
        foreach ($r in @($Config['mediumDisableStartupRun'])) { [void]$disableRun.Add([string]$r) }
        $trimWorkingSet = $true
        $tuneScheduler = $true
        $disableStartupBloat = $true
        $allowWslShutdown = [bool]$Config['includeWslShutdown']
    }

    if ($Level -eq 'Aggressive') {
        foreach ($p in @($Config['aggressiveKillProcesses'])) { [void]$killProcs.Add([string]$p) }
        foreach ($s in @($Config['aggressiveDisableServices'])) { [void]$stopServices.Add([string]$s) }
        foreach ($t in @($Config['aggressiveDisableTasks'])) { [void]$disableTasks.Add([string]$t) }
        foreach ($r in @($Config['aggressiveDisableStartupRun'])) { [void]$disableRun.Add([string]$r) }
        $standbyPurge = $true
    }

    $clusterSweepProcs = @()
    if ($ClusterAppliance) {
        $baseClusterSweep = if ($Config.Contains('clusterApplianceSweepProcesses') -and $null -ne $Config['clusterApplianceSweepProcesses']) {
            @($Config['clusterApplianceSweepProcesses'])
        } else {
            @($script:ClusterApplianceSweepProcesses)
        }
        $extraClusterSweep = if ($Config.Contains('clusterApplianceExtraSweepProcesses') -and $null -ne $Config['clusterApplianceExtraSweepProcesses']) {
            @($Config['clusterApplianceExtraSweepProcesses'])
        } else {
            @()
        }
        $clusterSweepProcs = Merge-UniqueStringArray $baseClusterSweep $extraClusterSweep
        foreach ($cp in @($clusterSweepProcs)) { [void]$killProcs.Add([string]$cp) }
    }

    foreach ($p in @($Config['extraKillProcesses'])) { [void]$killProcs.Add([string]$p) }
    foreach ($s in @($Config['extraDisableServices'])) { [void]$stopServices.Add([string]$s) }
    foreach ($t in @($Config['extraDisableTasks'])) { [void]$disableTasks.Add([string]$t) }
    foreach ($r in @($Config['extraDisableStartupRun'])) { [void]$disableRun.Add([string]$r) }

    return [ordered]@{
        level                          = $Level
        activeLevel                    = $Level.ToLowerInvariant()
        clusterAppliance               = [bool]$ClusterAppliance
        clusterApplianceSweepProcesses = $clusterSweepProcs
        killProcesses                  = (Merge-UniqueStringArray @() $killProcs.ToArray())
        stopServices                   = (Merge-UniqueStringArray @() $stopServices.ToArray())
        disableTasks                   = (Merge-UniqueStringArray @() $disableTasks.ToArray())
        disableStartupRun              = (Merge-UniqueStringArray @() $disableRun.ToArray())
        trimWorkingSet                 = $trimWorkingSet
        standbyPurge                   = $standbyPurge
        tuneScheduler                  = $tuneScheduler
        disableStartupBloat            = $disableStartupBloat
        allowWslShutdown               = $allowWslShutdown
    }
}

function Get-DefaultServerModeConfig {
    $lowKills = @('Widgets', 'GameBar', 'PhoneExperienceHost', 'CrossDeviceResume')
    $mediumKills = @(
        'OneDrive', 'Docker Desktop', 'com.docker.backend', 'com.docker.build', 'docker-scout',
        'Creative Cloud', 'CCXProcess', 'AdobeIPCBroker',
        'NVIDIA Overlay', 'NVIDIA Share', 'RadeonSoftware',
        'Discord', 'Spotify', 'Steam', 'Teams'
    )
    $aggressiveKills = @(
        'Salad.Bowl.Service', 'SaladBowl', 'GPUQuery_External_x64',
        'FvContainer', 'FvContainer.System', 'CoreSync',
        'Adobe Desktop Service', 'AdobeNotificationClient',
        'AMDRSServ', 'AMDRSSrcExt', 'AMDNoiseSuppression',
        'nvsphelper64', 'PresentMon_x64',
        'EpicGamesLauncher', 'Battle.net', 'Dropbox', 'GoogleDriveFS',
        'YourPhone', 'SearchApp', 'vmmem', 'vmmemWSL'
    )

    $mediumServices = @(
        'SysMain', 'WSearch', 'DiagTrack', 'Spooler', 'MapsBroker', 'lfsvc', 'WSAIFabricSvc'
    )
    $aggressiveServices = @(
        'NvContainerLocalSystem', 'FvSvc', 'SaladBowl', 'GigabyteUpdateService',
        'AMD Crash Defender Service', 'AMD External Events Utility', 'AmdPpkgSvc',
        'AdobeUpdateService', 'AdobeARMservice', 'AGMService', 'AGSService',
        'Fax', 'XblAuthManager', 'XblGameSave', 'XboxNetApiSvc', 'XboxGipSvc',
        'RetailDemo', 'WMPNetworkSvc', 'WerSvc', 'PcaSvc'
    )

    $mediumTasks = @(
        'StartCN', 'StartDVR', 'Launch Adobe CCXProcess', 'AMD Install Manager*', 'OneDrive*',
        'MicrosoftEdgeUpdateTaskMachine*', 'GoogleUpdaterTaskSystem*', 'XblGameSaveTask',
        'Microsoft Compatibility Appraiser', 'ProgramDataUpdater', 'Consolidator', 'UsbCeip'
    )
    $aggressiveTasks = @(
        'AMDRyzenMasterSDKTask', 'NvDriverUpdateCheckDaily_*', 'NVIDIA App SelfUpdate_*',
        'NvTmRep*', 'NvProfileUpdater*'
    )
    $mediumRun = @('Docker Desktop', 'OneDrive', 'AMDNoiseSuppression', 'Discord', 'Spotify', 'Steam', 'EpicGamesLauncher', 'Teams')

    return [ordered]@{
        schemaVersion                  = $script:SchemaVersion
        defaultLevel                   = 'Medium'
        defaultProfile                 = 'Safe'
        allowedHostnames               = @()
        cpuMinStateAcPct               = 5
        videoIdleSecAc                 = 600
        win32PrioritySeparationHex     = '0x18'
        closeBrowsersInSafe                 = $false
        closeBrowsersInDedicatedAI          = $false
        clusterApplianceEnabled             = $false
        disableHypervisorLaunch             = $false
        includeWslShutdown                  = $true
        terminalIdleThresholdMb             = 500
        ramGuardDelaySec                    = 45
        protectedProcesses                  = @($script:CoreProtectedProcesses)
        protectedCommandLinePatterns        = @('oflo-engine', 'oflo-rpc', 'jstack-router', 'oflo-mcp', 'oflo-verifyd')
        protectedServices                   = @($script:CoreProtectedServices)
        protectedTasks                      = @($script:CoreProtectedTasks)
        clusterApplianceSweepProcesses      = @($script:ClusterApplianceSweepProcesses)
        clusterApplianceExtraSweepProcesses = @()
        # 3-tier reboot-safe definitions
        lowDisableServices             = @()
        mediumDisableServices          = $mediumServices
        aggressiveDisableServices      = $aggressiveServices
        lowDisableTasks                = @()
        mediumDisableTasks             = $mediumTasks
        aggressiveDisableTasks         = $aggressiveTasks
        lowDisableStartupRun           = @()
        mediumDisableStartupRun        = $mediumRun
        aggressiveDisableStartupRun    = @()
        lowKillProcesses               = $lowKills
        mediumKillProcesses            = $mediumKills
        aggressiveKillProcesses        = $aggressiveKills
        # Backwards-compatible aliases
        safeDisableServices            = $mediumServices
        dedicatedAIDisableServices     = $aggressiveServices
        safeDisableTasks               = $mediumTasks
        dedicatedAIDisableTasks        = $aggressiveTasks
        safeDisableStartupRun          = $mediumRun
        safeKillProcesses              = (Merge-UniqueStringArray $lowKills $mediumKills)
        dedicatedAIKillProcesses       = $aggressiveKills
        dedicatedAIKillCmdLinePatterns = @('Adobe Creative Cloud Experience')
        extraDisableServices           = @()
        extraDisableTasks              = @()
        extraKillProcesses             = @()
        extraDisableStartupRun         = @()
        extraQuarantineStartupFiles    = @()
        defenderExcludePaths           = @()
        defenderExcludeProcesses       = @()
        firewallPorts                  = @(11434, 11435, 11437, 11438, 50052)
        clusterFirewallPorts           = @(11438, 50052)
        inference                      = [ordered]@{
            endpoint          = 'http://127.0.0.1:11434'
            engineEndpoint    = 'http://127.0.0.1:11436'
            protocol          = 'openai'
            model             = ''
            priorityClass     = 'High'
            priorityProcesses = @('oflo-engine', 'oflo-rpc', 'jstack-router', 'oflo-mcp', 'oflo-verifyd', 'Oflo')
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
    $candidates = New-Object 'System.Collections.Generic.List[string]'
    if (-not [string]::IsNullOrWhiteSpace($ConfigPath)) {
        $candidates.Add($ConfigPath)
    }
    if (-not [string]::IsNullOrWhiteSpace($env:SERVER_MODE_CONFIG)) {
        $candidates.Add($env:SERVER_MODE_CONFIG)
    }
    if (-not [string]::IsNullOrWhiteSpace($ScriptRoot)) {
        $candidates.Add((Join-Path $ScriptRoot 'server-mode.json'))
        $candidates.Add((Join-Path $ScriptRoot 'server-mode.local.json'))
    }
    $candidates.Add('C:\ProgramData\LocalAideServerMode\config\server-mode.json')
    $candidates.Add('C:\ProgramData\LocalAideServerMode\config\server-mode.local.json')

    foreach ($c in $candidates) {
        if ($c -and (Test-Path -LiteralPath $c)) {
            $resolvedPath = (Resolve-Path -LiteralPath $c).Path
            break
        }
    }

    if ($resolvedPath) {
        $user = Read-JsonHashtable -Path $resolvedPath
        if ($null -eq $user) { throw "Invalid or empty JSON config at $resolvedPath" }

        if ($user.Contains('defaultLevel')) {
            if ($script:ValidLevels -notcontains [string]$user['defaultLevel']) {
                throw "Invalid defaultLevel '$($user['defaultLevel'])'. Expected Low, Medium, or Aggressive."
            }
            $cfg['defaultLevel'] = [string]$user['defaultLevel']
        }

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

        foreach ($boolKey in @('allowThisHost', 'closeBrowsersInSafe', 'closeBrowsersInDedicatedAI', 'clusterApplianceEnabled', 'disableHypervisorLaunch', 'includeWslShutdown')) {
            if ($user.Contains($boolKey) -and $null -ne $user[$boolKey]) {
                $cfg[$boolKey] = ConvertTo-ConfigBool $user[$boolKey]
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
        if ($user.Contains('customAllowlistProcesses') -and $null -ne $user['customAllowlistProcesses']) {
            $cfg['protectedProcesses'] = Merge-UniqueStringArray $cfg['protectedProcesses'] $user['customAllowlistProcesses']
        }
        $cfg['protectedCommandLinePatterns'] = Merge-UniqueStringArray $cfg['protectedCommandLinePatterns'] $user['protectedCommandLinePatterns']
        $cfg['protectedServices'] = Merge-UniqueStringArray $cfg['protectedServices'] $user['protectedServices']
        $cfg['protectedTasks'] = Merge-UniqueStringArray $cfg['protectedTasks'] $user['protectedTasks']

        foreach ($listKey in @('extraDisableServices', 'extraDisableTasks', 'extraKillProcesses', 'extraDisableStartupRun', 'extraQuarantineStartupFiles', 'clusterApplianceExtraSweepProcesses')) {
            if ($user.Contains($listKey) -and $null -ne $user[$listKey]) {
                foreach ($entry in @($user[$listKey])) {
                    if (-not (Test-SafeNamePattern ([string]$entry))) {
                        throw "Rejected unsafe pattern '$entry' in $listKey."
                    }
                }
                $cfg[$listKey] = Merge-UniqueStringArray @() $user[$listKey]
            }
        }
        if ($user.Contains('clusterApplianceSweepProcesses') -and $null -ne $user['clusterApplianceSweepProcesses']) {
            foreach ($entry in @($user['clusterApplianceSweepProcesses'])) {
                if (-not (Test-SafeNamePattern ([string]$entry))) {
                    throw "Rejected unsafe pattern '$entry' in clusterApplianceSweepProcesses."
                }
            }
            $cfg['clusterApplianceSweepProcesses'] = Merge-UniqueStringArray @() $user['clusterApplianceSweepProcesses']
        }

        if ($user.Contains('defenderExcludePaths') -and $null -ne $user['defenderExcludePaths']) {
            $validPaths = New-Object 'System.Collections.Generic.List[string]'
            foreach ($p in @($user['defenderExcludePaths'])) {
                if (-not (Test-ValidDefenderPath ([string]$p))) {
                    throw "Rejected unsafe Defender exclusion path '$p' (no wildcards, root drives, or Windows dir)."
                }
                $validPaths.Add([string]$p)
            }
            $cfg['defenderExcludePaths'] = @($validPaths.ToArray())
        }

        if ($user.Contains('defenderExcludeProcesses') -and $null -ne $user['defenderExcludeProcesses']) {
            $validProcs = New-Object 'System.Collections.Generic.List[string]'
            foreach ($p in @($user['defenderExcludeProcesses'])) {
                if (-not (Test-ValidDefenderProcess ([string]$p))) {
                    throw "Rejected unsafe Defender exclusion process '$p' (generic interpreters and wildcards forbidden)."
                }
                $validProcs.Add([string]$p)
            }
            $cfg['defenderExcludeProcesses'] = @($validProcs.ToArray())
        }

        if ($user.Contains('firewallPorts') -and $null -ne $user['firewallPorts']) {
            $ports = New-Object 'System.Collections.Generic.List[int]'
            foreach ($pt in @($user['firewallPorts'])) {
                $num = [int]$pt
                if ($num -lt 1 -or $num -gt 65535) { throw "Invalid firewall port $pt." }
                $ports.Add($num)
            }
            $cfg['firewallPorts'] = @($ports.ToArray())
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
    $candidates = New-Object 'System.Collections.Generic.List[string]'
    if (-not [string]::IsNullOrWhiteSpace($env:LOCAL_AIDE_STATE_DIR)) {
        $candidates.Add((Join-Path $env:LOCAL_AIDE_STATE_DIR 'oflo-config.json'))
    }
    if (-not [string]::IsNullOrWhiteSpace($env:USERPROFILE)) {
        $candidates.Add((Join-Path $env:USERPROFILE 'local-aide\state\oflo-config.json'))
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
            $roleName = ([string]$obj['role']).Trim()
            return ($roleName -ieq 'Host' -or $roleName -ieq 'Cluster' -or $roleName -ieq 'Node')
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
    if ($Config.Contains('allowThisHost') -and (ConvertTo-ConfigBool $Config['allowThisHost'])) { return $true }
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
    $normalizedPatterns = New-Object System.Collections.ArrayList
    foreach ($p in @($Config['protectedProcesses'])) {
        $ps = [string]$p
        if ([string]::IsNullOrWhiteSpace($ps)) { continue }
        [void]$normalizedPatterns.Add($ps)
        $stripped = $ps -replace '\.exe$', ''
        if ($stripped -ne $ps -and -not [string]::IsNullOrWhiteSpace($stripped)) {
            [void]$normalizedPatterns.Add($stripped)
        }
    }
    $allPatterns = $normalizedPatterns.ToArray()
    if (Test-WildcardListMatch -Target $cleanName -Patterns $allPatterns) { return $true }
    if ($ProcessName -and (Test-WildcardListMatch -Target $ProcessName -Patterns $allPatterns)) { return $true }
    if ($cleanName -in @('python', 'pythonw') -and -not [string]::IsNullOrWhiteSpace($CommandLine)) {
        foreach ($trx in @($script:TrainingCommandLinePatterns)) {
            if ($CommandLine -match [string]$trx) { return $true }
        }
    }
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
        stoppedServices         = @()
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

function Test-ServerModeLockStale {
    param($LockInfo)
    if ($null -eq $LockInfo -or -not ($LockInfo -is [System.Collections.IDictionary])) { return $true }
    if (-not $LockInfo.Contains('pid') -or $null -eq $LockInfo['pid']) { return $true }
    $lockPid = 0
    if (-not [int]::TryParse([string]$LockInfo['pid'], [ref]$lockPid) -or $lockPid -le 0) { return $true }

    $proc = Get-Process -Id $lockPid -ErrorAction SilentlyContinue
    if ($null -eq $proc) { return $true }
    try {
        if ($LockInfo.Contains('processStartUtc') -and -not [string]::IsNullOrWhiteSpace([string]$LockInfo['processStartUtc'])) {
            $recordedUtc = [DateTimeOffset]::Parse([string]$LockInfo['processStartUtc'], [System.Globalization.CultureInfo]::InvariantCulture).UtcDateTime
            $actualUtc = $proc.StartTime.ToUniversalTime()
            if ([math]::Abs(($actualUtc - $recordedUtc).TotalSeconds) -gt 2.0) {
                return $true
            }
        }
        return $false
    } catch {
        # If process exited or start time cannot be inspected, treat lock as stale only if exited
        try { return [bool]$proc.HasExited } catch { return $false }
    } finally {
        $proc.Dispose()
    }
}

function Test-ServerModeLockActive {
    param([Parameter(Mandatory = $true)][string]$StateDir)
    $inProgPath = Join-Path $StateDir 'operation-in-progress.json'
    if (-not (Test-Path -LiteralPath $inProgPath)) { return $false }
    try {
        $raw = [System.IO.File]::ReadAllText($inProgPath, [System.Text.Encoding]::UTF8)
        if ([string]::IsNullOrWhiteSpace($raw)) { return $false }
        $info = ConvertTo-HashtableDeep ($raw | ConvertFrom-Json)
        return (-not (Test-ServerModeLockStale -LockInfo $info))
    } catch {
        return $false
    }
}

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

    # Reclaim corrupt or stale in-progress marker (verifying both PID liveness and process start time)
    $inProgPath = Join-Path $StateDir 'operation-in-progress.json'
    if (Test-Path -LiteralPath $inProgPath) {
        $prev = $null
        try {
            $prev = Read-JsonHashtable -Path $inProgPath
        } catch {
            $prev = $null
        }
        if ($null -eq $prev -or (Test-ServerModeLockStale -LockInfo $prev)) {
            Remove-Item -LiteralPath $inProgPath -Force -ErrorAction SilentlyContinue
            Remove-Item -LiteralPath "$inProgPath.bak" -Force -ErrorAction SilentlyContinue
        }
    }

    $selfStartUtc = (Get-Date).ToUniversalTime().ToString('o')
    $selfProc = Get-Process -Id $PID -ErrorAction SilentlyContinue
    if ($null -ne $selfProc) {
        try { $selfStartUtc = $selfProc.StartTime.ToUniversalTime().ToString('o') } catch {} finally { $selfProc.Dispose() }
    }

    Write-AtomicJson -Path $inProgPath -Object ([ordered]@{
        pid             = $PID
        processStartUtc = $selfStartUtc
        startedUtc      = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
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
        if ($LockHandle.InProgPath -and (Test-Path -LiteralPath "$($LockHandle.InProgPath).bak")) {
            Remove-Item -LiteralPath "$($LockHandle.InProgPath).bak" -Force -ErrorAction SilentlyContinue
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
    try {
        Ensure-ServerModeNativeApi
        $schemeGuid = [ServerModeNativeApi]::GetActivePowerSchemeGuid()
        if ($schemeGuid -ne [Guid]::Empty) {
            $friendly = [ServerModeNativeApi]::GetPowerSchemeFriendlyName($schemeGuid)
            if (-not [string]::IsNullOrWhiteSpace($friendly)) { return [string]$friendly }
            return $schemeGuid.ToString().ToLowerInvariant()
        }
    } catch {}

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

function Parse-NvidiaSmiGpuMetricsCsv {
    param([string]$CsvOutput)
    if ([string]::IsNullOrWhiteSpace($CsvOutput)) { return $null }
    $totalVram = 0.0
    $freeVram = 0.0
    $usedVram = 0.0
    $maxTemp = $null
    $maxUtil = $null
    $count = 0
    foreach ($line in ($CsvOutput -split "`r?`n")) {
        $trimmed = $line.Trim()
        if ([string]::IsNullOrWhiteSpace($trimmed)) { continue }
        $parts = $trimmed -split ',\s*'
        if ($parts.Count -lt 5) { continue }
        $t = 0.0; $f = 0.0; $u = 0.0; $tmp = 0.0; $ut = 0.0
        if ([double]::TryParse($parts[0], [ref]$t)) { $totalVram += $t }
        if ([double]::TryParse($parts[1], [ref]$f)) { $freeVram += $f }
        if ([double]::TryParse($parts[2], [ref]$u)) { $usedVram += $u }
        if ([double]::TryParse($parts[3], [ref]$tmp)) {
            if ($null -eq $maxTemp -or $tmp -gt $maxTemp) { $maxTemp = $tmp }
        }
        if ([double]::TryParse($parts[4], [ref]$ut)) {
            if ($null -eq $maxUtil -or $ut -gt $maxUtil) { $maxUtil = $ut }
        }
        $count++
    }
    if ($count -eq 0) { return $null }
    return [ordered]@{
        gpuVramTotalMb = [math]::Round($totalVram, 2)
        gpuVramFreeMb  = [math]::Round($freeVram, 2)
        gpuVramUsedMb  = [math]::Round($usedVram, 2)
        gpuTempC       = if ($null -ne $maxTemp) { [math]::Round($maxTemp, 1) } else { $null }
        gpuUtilPct     = if ($null -ne $maxUtil) { [math]::Round($maxUtil, 1) } else { $null }
    }
}

function Get-SystemMetricsSnapshot {
    $ramTotalMb = 0.0
    $ramFreeMb = 0.0
    $ramUsedMb = 0.0
    try {
        $mem = Get-PhysicalMemorySnapshot -Decimals 2
        $ramTotalMb = [double]$mem['totalMb']
        $ramFreeMb = [double]$mem['freeMb']
        $ramUsedMb = [double]$mem['usedMb']
    } catch {}

    $cpuPct = 0.0
    try {
        $cpu = Get-CimInstance -ClassName Win32_PerfFormattedData_PerfOS_Processor -Filter "Name='_Total'" -ErrorAction Stop | Select-Object -First 1
        if ($null -ne $cpu -and $null -ne $cpu.PercentProcessorTime) {
            $cpuPct = [math]::Round([double]$cpu.PercentProcessorTime, 2)
        }
    } catch {}

    $gpuVramTotalMb = $null
    $gpuVramFreeMb = $null
    $gpuVramUsedMb = $null
    $gpuTempC = $null
    $gpuUtilPct = $null
    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $nvCmd = Get-Command nvidia-smi -ErrorAction SilentlyContinue
        if ($null -ne $nvCmd) {
            $nvOut = & $nvCmd.Source --query-gpu=memory.total,memory.free,memory.used,temperature.gpu,utilization.gpu --format=csv,noheader,nounits 2>$null
            if ($LASTEXITCODE -eq 0 -and $null -ne $nvOut) {
                $gpuParsed = Parse-NvidiaSmiGpuMetricsCsv -CsvOutput ((@($nvOut) | ForEach-Object { [string]$_ }) -join "`n")
                if ($null -ne $gpuParsed) {
                    $gpuVramTotalMb = $gpuParsed['gpuVramTotalMb']
                    $gpuVramFreeMb = $gpuParsed['gpuVramFreeMb']
                    $gpuVramUsedMb = $gpuParsed['gpuVramUsedMb']
                    $gpuTempC = $gpuParsed['gpuTempC']
                    $gpuUtilPct = $gpuParsed['gpuUtilPct']
                }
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
        gpuVramTotalMb  = $gpuVramTotalMb
        gpuVramFreeMb   = $gpuVramFreeMb
        gpuVramUsedMb   = $gpuVramUsedMb
        gpuTempC        = $gpuTempC
        gpuUtilPct      = $gpuUtilPct
        activePowerPlan = $powerPlan
        capturedAtUtc   = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
    }
}

function New-ServerModeMetricsDelta {
    param(
        [Parameter(Mandatory = $true)][System.Collections.IDictionary]$Before,
        [Parameter(Mandatory = $true)][System.Collections.IDictionary]$After,
        [int]$ProcessesTrimmedCount = 0,
        [int]$ServicesSuspendedCount = 0,
        [string]$ActiveLevel = 'desktop'
    )
    $bRam = if ($Before.Contains('ramUsedMb') -and $null -ne $Before['ramUsedMb']) { [double]$Before['ramUsedMb'] } else { 0.0 }
    $aRam = if ($After.Contains('ramUsedMb') -and $null -ne $After['ramUsedMb']) { [double]$After['ramUsedMb'] } else { 0.0 }
    $ramReclaimed = [math]::Round($bRam - $aRam, 2)
    $ramTotal = if ($After.Contains('ramTotalMb') -and $null -ne $After['ramTotalMb']) { [math]::Round([double]$After['ramTotalMb'], 2) } else { 0.0 }
    $ramFree = if ($After.Contains('ramFreeMb') -and $null -ne $After['ramFreeMb']) { [math]::Round([double]$After['ramFreeMb'], 2) } else { 0.0 }

    $bCpu = if ($Before.Contains('cpuPct') -and $null -ne $Before['cpuPct']) { [double]$Before['cpuPct'] } else { 0.0 }
    $aCpu = if ($After.Contains('cpuPct') -and $null -ne $After['cpuPct']) { [double]$After['cpuPct'] } else { 0.0 }
    $cpuDelta = [math]::Round($aCpu - $bCpu, 2)

    $bVram = if ($Before.Contains('gpuVramUsedMb') -and $null -ne $Before['gpuVramUsedMb']) { [double]$Before['gpuVramUsedMb'] } else { $null }
    $aVram = if ($After.Contains('gpuVramUsedMb') -and $null -ne $After['gpuVramUsedMb']) { [double]$After['gpuVramUsedMb'] } else { $null }
    $vramFreed = if ($null -ne $bVram -and $null -ne $aVram) { [math]::Round($bVram - $aVram, 2) } else { 0.0 }

    $vramTotal = if ($After.Contains('gpuVramTotalMb') -and $null -ne $After['gpuVramTotalMb']) { [double]$After['gpuVramTotalMb'] } else { $null }
    $vramFree = if ($After.Contains('gpuVramFreeMb') -and $null -ne $After['gpuVramFreeMb']) { [double]$After['gpuVramFreeMb'] } else { $null }
    $gpuTemp = if ($After.Contains('gpuTempC') -and $null -ne $After['gpuTempC']) { [double]$After['gpuTempC'] } else { $null }
    $gpuUtil = if ($After.Contains('gpuUtilPct') -and $null -ne $After['gpuUtilPct']) { [double]$After['gpuUtilPct'] } else { $null }

    $plan = if ($After.Contains('activePowerPlan') -and -not [string]::IsNullOrWhiteSpace([string]$After['activePowerPlan'])) {
        [string]$After['activePowerPlan']
    } else {
        'Unknown'
    }

    return [ordered]@{
        activeLevel            = $ActiveLevel
        rebootSafe             = $true
        beforeRamUsedMb        = [math]::Round($bRam, 2)
        afterRamUsedMb         = [math]::Round($aRam, 2)
        ramReclaimedMb         = $ramReclaimed
        ramTotalMb             = $ramTotal
        ramFreeMb              = $ramFree
        beforeCpuPct           = [math]::Round($bCpu, 2)
        afterCpuPct            = [math]::Round($aCpu, 2)
        cpuDeltaPct            = $cpuDelta
        beforeGpuVramUsedMb    = $bVram
        afterGpuVramUsedMb     = $aVram
        gpuVramFreedMb         = $vramFreed
        gpuVramTotalMb         = $vramTotal
        gpuVramFreeMb          = $vramFree
        gpuTempC               = $gpuTemp
        gpuUtilPct             = $gpuUtil
        trimmedProcessCount    = [int]$ProcessesTrimmedCount
        stoppedServiceCount    = [int]$ServicesSuspendedCount
        processesTrimmedCount  = [int]$ProcessesTrimmedCount
        servicesSuspendedCount = [int]$ServicesSuspendedCount
        activePowerPlan        = $plan
        capturedAtUtc          = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
    }
}

function Get-GpuVramByPidMap {
    $map = @{}
    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $nvCmd = Get-Command nvidia-smi -ErrorAction SilentlyContinue
        if ($null -ne $nvCmd) {
            $xmlOut = (@(& $nvCmd.Source -q -x 2>$null) | ForEach-Object { [string]$_ }) -join "`n"
            if ($LASTEXITCODE -eq 0 -and -not [string]::IsNullOrWhiteSpace($xmlOut)) {
                $gpus = @(Parse-NvidiaSmiXml -XmlText $xmlOut)
                foreach ($gpu in $gpus) {
                    if ($null -eq $gpu -or -not $gpu.Contains('clients')) { continue }
                    foreach ($client in @($gpu['clients'])) {
                        if ($null -eq $client) { continue }
                        $cPid = [int]$client['pid']
                        if ($cPid -le 0) { continue }
                        $cVram = if ($null -ne $client['usedVramMb']) { [double]$client['usedVramMb'] } else { 0.0 }
                        if ($map.ContainsKey($cPid)) {
                            $map[$cPid] = [math]::Round(([double]$map[$cPid]) + $cVram, 2)
                        } else {
                            $map[$cPid] = [math]::Round($cVram, 2)
                        }
                    }
                }
            }
        }
    } catch {
    } finally {
        $ErrorActionPreference = $prev
    }
    return $map
}

function Get-ClusterApplianceSweepPlan {
    param(
        [Parameter(Mandatory = $true)][System.Collections.IDictionary]$Config,
        [object[]]$Processes,
        [hashtable]$GpuVramByPid,
        [int]$SelfPid = $PID
    )
    $allProcs = if ($null -ne $Processes) {
        @($Processes)
    } else {
        @(Get-CimInstance -ClassName Win32_Process -ErrorAction SilentlyContinue)
    }
    $vramMap = if ($null -ne $GpuVramByPid) { $GpuVramByPid } else { @{} }

    $baseSweep = if ($Config.Contains('clusterApplianceSweepProcesses') -and $null -ne $Config['clusterApplianceSweepProcesses']) {
        @($Config['clusterApplianceSweepProcesses'])
    } else {
        @($script:ClusterApplianceSweepProcesses)
    }
    $extraSweep = if ($Config.Contains('clusterApplianceExtraSweepProcesses') -and $null -ne $Config['clusterApplianceExtraSweepProcesses']) {
        @($Config['clusterApplianceExtraSweepProcesses'])
    } else {
        @()
    }
    $extraKills = if ($Config.Contains('extraKillProcesses') -and $null -ne $Config['extraKillProcesses']) {
        @($Config['extraKillProcesses'])
    } else {
        @()
    }
    $sweepPatterns = Merge-UniqueStringArray (Merge-UniqueStringArray $baseSweep $extraSweep) $extraKills

    $targets = New-Object System.Collections.ArrayList
    $skippedProtected = New-Object System.Collections.ArrayList
    $estRamMb = 0.0
    $estVramMb = 0.0

    foreach ($proc in $allProcs) {
        if ($null -eq $proc) { continue }
        $pidProp = $proc.PSObject.Properties['ProcessId']
        if ($null -eq $pidProp) { $pidProp = $proc.PSObject.Properties['Id'] }
        if ($null -eq $pidProp -or $null -eq $pidProp.Value) { continue }
        $procId = [int]$pidProp.Value
        if ($procId -le 4 -or $procId -eq $SelfPid) { continue }

        $nameProp = $proc.PSObject.Properties['Name']
        if ($null -eq $nameProp) { $nameProp = $proc.PSObject.Properties['ProcessName'] }
        $rawName = if ($null -ne $nameProp -and $null -ne $nameProp.Value) { [string]$nameProp.Value } else { '' }
        if ([string]::IsNullOrWhiteSpace($rawName)) { continue }
        $cleanName = $rawName -replace '\.exe$', ''

        $cmdProp = $proc.PSObject.Properties['CommandLine']
        $cmdLine = if ($null -ne $cmdProp -and $null -ne $cmdProp.Value) { [string]$cmdProp.Value } else { '' }

        $matched = $false
        foreach ($pat in @($sweepPatterns)) {
            $patStr = [string]$pat
            $patClean = $patStr -replace '\.exe$', ''
            if ($cleanName -like $patClean -or $rawName -like $patStr) {
                $matched = $true
                break
            }
        }
        if (-not $matched) { continue }

        # Strict Protected Allowlist & user server-mode.local.json allowlist check FIRST
        if (Test-ProtectedProcess -ProcessName $rawName -CommandLine $cmdLine -Config $Config) {
            [void]$skippedProtected.Add([ordered]@{
                pid    = $procId
                name   = $cleanName
                reason = 'StrictProtectedAllowlist'
            })
            continue
        }
        if ($cleanName -ieq 'msedgewebview2') {
            $ppidProp = $proc.PSObject.Properties['ParentProcessId']
            $parentId = if ($null -ne $ppidProp -and $null -ne $ppidProp.Value) { [int]$ppidProp.Value } else { 0 }
            if (Test-ProtectedWebView2 -ParentProcessId $parentId -AllProcesses $allProcs -Config $Config) {
                [void]$skippedProtected.Add([ordered]@{
                    pid    = $procId
                    name   = $cleanName
                    reason = 'ProtectedWebView2Parent'
                })
                continue
            }
        }

        $wsBytes = 0L
        $wsProp = $proc.PSObject.Properties['WorkingSetSize']
        if ($null -eq $wsProp) { $wsProp = $proc.PSObject.Properties['WorkingSet64'] }
        if ($null -ne $wsProp -and $null -ne $wsProp.Value) {
            try { $wsBytes = [long]$wsProp.Value } catch { $wsBytes = 0L }
        }
        $ramMb = [math]::Round(($wsBytes / 1MB), 2)
        $vramMb = if ($vramMap.ContainsKey($procId)) { [math]::Round([double]$vramMap[$procId], 2) } else { 0.0 }

        $estRamMb += $ramMb
        $estVramMb += $vramMb
        [void]$targets.Add([ordered]@{
            pid    = $procId
            name   = $cleanName
            ramMb  = $ramMb
            vramMb = $vramMb
        })
    }

    $estRamMb = [math]::Round($estRamMb, 2)
    $estVramMb = [math]::Round($estVramMb, 2)
    $estTotalMb = [math]::Round($estRamMb + $estVramMb, 2)

    return [ordered]@{
        targets                = @($targets.ToArray())
        targetCount            = $targets.Count
        skippedProtected       = @($skippedProtected.ToArray())
        skippedProtectedCount  = $skippedProtected.Count
        estimatedRamReclaimMb  = $estRamMb
        estimatedVramReclaimMb = $estVramMb
        estimatedReclaimedMb   = $estTotalMb
    }
}

function Invoke-ClusterApplianceProcessSweep {
    param(
        [Parameter(Mandatory = $true)][System.Collections.IDictionary]$Config,
        [switch]$DryRun,
        [object[]]$Processes,
        [hashtable]$GpuVramByPid,
        [int]$SelfPid = $PID
    )
    $effectiveVramMap = if ($null -ne $GpuVramByPid) {
        $GpuVramByPid
    } elseif ($null -eq $Processes) {
        Get-GpuVramByPidMap
    } else {
        @{}
    }

    $plan = Get-ClusterApplianceSweepPlan -Config $Config -Processes $Processes -GpuVramByPid $effectiveVramMap -SelfPid $SelfPid
    $targets = @($plan['targets'])
    $skipped = @($plan['skippedProtected'])
    $warningsList = New-Object 'System.Collections.Generic.List[string]'
    $errorsList = New-Object 'System.Collections.Generic.List[string]'

    if ($DryRun) {
        return [ordered]@{
            status                 = if ($targets.Count -gt 0) { 'DryRun' } else { 'Clean' }
            dryRun                 = $true
            killedCount            = 0
            killed                 = @()
            wouldKillCount         = $targets.Count
            wouldKill              = $targets
            skippedProtectedCount  = $skipped.Count
            skippedProtected       = $skipped
            estimatedRamReclaimMb  = [double]$plan['estimatedRamReclaimMb']
            estimatedVramReclaimMb = [double]$plan['estimatedVramReclaimMb']
            estimatedReclaimedMb   = [double]$plan['estimatedReclaimedMb']
            actualRamReclaimedMb   = 0.0
            warnings               = @($warningsList.ToArray())
            errors                 = @($errorsList.ToArray())
            sweptAtUtc             = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
        }
    }

    $killedList = New-Object 'System.Collections.Generic.List[object]'
    $ramBeforeMb = $null
    if ($null -eq $Processes -and $targets.Count -gt 0) {
        try {
            $ramBeforeMb = [double](Get-PhysicalMemorySnapshot -Decimals 2)['freeMb']
        } catch {}
    }

    foreach ($t in $targets) {
        $tPid = [int]$t['pid']
        $tName = [string]$t['name']
        try {
            Stop-Process -Id $tPid -Force -ErrorAction Stop
            $killedList.Add($t)
        } catch {
            $warningsList.Add("Could not stop $tName (PID $tPid): $_")
        }
    }

    $actualReclaimedMb = 0.0
    if ($null -ne $ramBeforeMb -and $killedList.Count -gt 0) {
        Start-Sleep -Milliseconds 500
        try {
            $ramAfterMb = [double](Get-PhysicalMemorySnapshot -Decimals 2)['freeMb']
            $actualReclaimedMb = [math]::Round([math]::Max(0.0, $ramAfterMb - $ramBeforeMb), 2)
        } catch {}
    }

    $status = if ($errorsList.Count -gt 0) { 'Failed' } elseif ($killedList.Count -gt 0) { 'Applied' } else { 'Clean' }
    return [ordered]@{
        status                 = $status
        dryRun                 = $false
        killedCount            = $killedList.Count
        killed                 = @($killedList.ToArray())
        wouldKillCount         = $targets.Count
        wouldKill              = $targets
        skippedProtectedCount  = $skipped.Count
        skippedProtected       = $skipped
        estimatedRamReclaimMb  = [double]$plan['estimatedRamReclaimMb']
        estimatedVramReclaimMb = [double]$plan['estimatedVramReclaimMb']
        estimatedReclaimedMb   = [double]$plan['estimatedReclaimedMb']
        actualRamReclaimedMb   = $actualReclaimedMb
        warnings               = @($warningsList.ToArray())
        errors                 = @($errorsList.ToArray())
        sweptAtUtc             = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
    }
}

# --- 8-State Machine & Boot-ID Reconciliation ---

function New-DefaultServerModeState {
    param([string]$CurrentBootIdUtc)
    $emptyMetrics = [ordered]@{
        activeLevel            = 'desktop'
        rebootSafe             = $true
        beforeRamUsedMb        = 0.0
        afterRamUsedMb         = 0.0
        ramReclaimedMb         = 0.0
        ramTotalMb             = 0.0
        ramFreeMb              = 0.0
        beforeCpuPct           = 0.0
        afterCpuPct            = 0.0
        cpuDeltaPct            = 0.0
        beforeGpuVramUsedMb    = $null
        afterGpuVramUsedMb     = $null
        gpuVramFreedMb         = 0.0
        gpuVramTotalMb         = $null
        gpuVramFreeMb          = $null
        gpuTempC               = $null
        gpuUtilPct             = $null
        trimmedProcessCount    = 0
        stoppedServiceCount    = 0
        processesTrimmedCount  = 0
        servicesSuspendedCount = 0
        activePowerPlan        = 'Unknown'
    }
    return [ordered]@{
        schemaVersion          = $script:SchemaVersion
        phase                  = 'NormalDesktop'
        enabled                = $false
        activeLevel            = 'desktop'
        clusterAppliance       = $false
        rebootSafe             = $true
        activeProfile          = $null
        bootTierApplied        = $false
        rebootPending          = $false
        rebootReasons          = @()
        appliedAtUtc           = $null
        appliedAtBootUtc       = $CurrentBootIdUtc
        restoredAtUtc          = $null
        restoredAtBootUtc      = $null
        autoReconciledReboot   = $false
        stoppedServices        = @()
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
        ramTotalMb             = 0.0
        ramFreeMb              = 0.0
        cpuDeltaPct            = 0.0
        gpuVramFreedMb         = 0.0
        gpuVramTotalMb         = $null
        gpuVramFreeMb          = $null
        gpuTempC               = $null
        gpuUtilPct             = $null
        trimmedProcessCount    = 0
        stoppedServiceCount    = 0
        processesTrimmedCount  = 0
        servicesSuspendedCount = 0
        activePowerPlan        = 'Unknown'
        summary                = [ordered]@{
            activeLevel             = 'desktop'
            rebootSafe              = $true
            ramFreedMb              = 0.0
            beforeRamUsedMb         = 0.0
            afterRamUsedMb          = 0.0
            ramReclaimedMb          = 0.0
            ramTotalMb              = 0.0
            ramFreeMb               = 0.0
            cpuDeltaPct             = 0.0
            gpuVramFreedMb          = 0.0
            gpuVramTotalMb          = $null
            gpuVramFreeMb           = $null
            gpuTempC                = $null
            gpuUtilPct              = $null
            trimmedProcessCount     = 0
            stoppedServiceCount     = 0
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
        [System.Collections.IDictionary]$KernelLiveCheck,
        [bool]$HasActiveLock = $false
    )
    $copy = ConvertTo-HashtableDeep $State
    $phase = [string]$copy['phase']
    $appliedBoot = if ($copy.Contains('appliedAtBootUtc')) { [string]$copy['appliedAtBootUtc'] } else { '' }
    $bootChanged = (-not [string]::IsNullOrWhiteSpace($appliedBoot) -and -not [string]::IsNullOrWhiteSpace($CurrentBootIdUtc) -and $appliedBoot -ne $CurrentBootIdUtc)
    $isEnabled = ($copy.Contains('enabled') -and [bool]$copy['enabled'])
    $copy['rebootSafe'] = $true

    if (-not $copy.Contains('activeLevel') -or [string]::IsNullOrWhiteSpace([string]$copy['activeLevel'])) {
        if (-not $isEnabled) {
            $copy['activeLevel'] = 'desktop'
        } elseif ($copy.Contains('activeProfile') -and [string]$copy['activeProfile'] -ieq 'DedicatedAI') {
            $copy['activeLevel'] = 'aggressive'
        } else {
            $copy['activeLevel'] = 'medium'
        }
    }

    # Reboot-safety invariant: after ANY reboot, runtime-only Server Mode (or stranded transition) cleanly resets to NormalDesktop/desktop.
    if ($bootChanged -and $phase -eq 'NormalDesktop_RebootPending') {
        $copy['phase'] = 'NormalDesktop'
        $copy['enabled'] = $false
        $copy['activeLevel'] = 'desktop'
        $copy['clusterAppliance'] = $false
        $copy['activeProfile'] = $null
        $copy['bootTierApplied'] = $false
        $copy['rebootPending'] = $false
        $copy['rebootReasons'] = @()
        $copy['stoppedServices'] = @()
        $copy['stoppedServiceCount'] = 0
        $copy['servicesSuspendedCount'] = 0
        $copy['autoReconciledReboot'] = $true
        $copy['lastUpdatedUtc'] = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
    } elseif ($bootChanged -and ($isEnabled -or $phase -in @('Applying', 'Restoring', 'ServerModeLow', 'ServerModeMedium', 'ServerModeAggressive', 'ServerModeSafe', 'ServerModeDedicatedAI_Active', 'ServerModeDedicatedAI_RebootPending'))) {
        $copy['phase'] = 'NormalDesktop'
        $copy['enabled'] = $false
        $copy['activeLevel'] = 'desktop'
        $copy['clusterAppliance'] = $false
        $copy['activeProfile'] = $null
        $copy['bootTierApplied'] = $false
        $copy['rebootPending'] = $false
        $copy['rebootReasons'] = @()
        $copy['failedModules'] = @()
        $copy['stoppedServices'] = @()
        $copy['stoppedServiceCount'] = 0
        $copy['servicesSuspendedCount'] = 0
        $copy['autoReconciledReboot'] = $true
        $copy['lastUpdatedUtc'] = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
    } elseif (-not $HasActiveLock -and $phase -in @('Applying', 'Restoring')) {
        # Crash/interruption recovery: reconcile stranded transition phases cleanly to Degraded
        $marker = if ($phase -eq 'Applying') { 'interrupted_apply' } else { 'interrupted_restore' }
        $existingFailed = New-Object 'System.Collections.Generic.List[string]'
        if ($copy.Contains('failedModules') -and $null -ne $copy['failedModules']) {
            foreach ($fm in @($copy['failedModules'])) {
                if (-not [string]::IsNullOrWhiteSpace([string]$fm)) { $existingFailed.Add([string]$fm) }
            }
        }
        if (-not $existingFailed.Contains($marker)) { $existingFailed.Add($marker) }
        $copy['phase'] = 'Degraded'
        $copy['enabled'] = $false
        $copy['activeLevel'] = 'desktop'
        $copy['failedModules'] = @($existingFailed.ToArray())
        $copy['lastUpdatedUtc'] = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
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
    'ConvertTo-ConfigBool',
    'Ensure-ServerModeNativeApi',
    'Get-PhysicalMemorySnapshot',
    'Test-CurrentTokenPrivilege',
    'Get-ActivePowerSchemeSnapshot',
    'Get-KernelLiveCheck',
    'Write-AtomicJson',
    'Read-JsonHashtable',
    'Get-FileSha256Hex',
    'Get-CurrentBootIdUtc',
    'Resolve-ServerModeLevel',
    'Get-ServerModeLevelPlan',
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
    'Get-GpuVramByPidMap',
    'Get-ClusterApplianceSweepPlan',
    'Invoke-ClusterApplianceProcessSweep',
    'Parse-PowerCfgActiveGuid',
    'Parse-PowerCfgAcIndex',
    'Parse-NvidiaSmiXml',
    'Parse-NvidiaSmiVramUsedMb',
    'Parse-NvidiaSmiGpuMetricsCsv',
    'Get-ActivePowerPlanName',
    'Get-SystemMetricsSnapshot',
    'New-ServerModeMetricsDelta',
    'Merge-SecEditPrivilegeLine',
    'Get-BaselineSnapshotPath',
    'Read-BaselineSnapshot',
    'Save-BaselineKeyOnce',
    'Write-BaselineSnapshot',
    'Test-ServerModeLockStale',
    'Test-ServerModeLockActive',
    'Enter-ServerModeLock',
    'Exit-ServerModeLock',
    'New-DefaultServerModeState',
    'Resolve-ReconciledState'
)
