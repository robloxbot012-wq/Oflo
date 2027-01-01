#Requires -Version 5.1
# Register Hybrid WPF Oflo.exe as native Windows app ("Offload") & login auto-start (no admin required)
[CmdletBinding()]
param(
    [string]$ExePath = ''
)

$ErrorActionPreference = 'Stop'
$RepoRoot       = Split-Path -Parent $PSScriptRoot
$DistExe        = Join-Path $RepoRoot 'dist\Oflo.exe'
$MonitorDistExe = Join-Path $RepoRoot 'local-aide\monitor\dist\Oflo.exe'
if ([string]::IsNullOrWhiteSpace($ExePath)) {
    $ExePath = if (Test-Path -LiteralPath $DistExe) { $DistExe } elseif (Test-Path -LiteralPath $MonitorDistExe) { $MonitorDistExe } else { $null }
} elseif (-not (Test-Path -LiteralPath $ExePath)) {
    throw "Specified Oflo.exe not found at $ExePath."
}

if (-not $ExePath) {
    throw "Oflo.exe not found at $DistExe or $MonitorDistExe. Run scripts/build-oflo.ps1 first."
}

$InstallDir  = Split-Path -Parent $ExePath
$BundledIcon = Join-Path $InstallDir 'app.ico'
$AssetIcon   = Join-Path $RepoRoot 'local-aide\monitor\Assets\app.ico'
$IconPath    = if (Test-Path -LiteralPath $BundledIcon) { $BundledIcon } elseif (Test-Path -LiteralPath $AssetIcon) { $AssetIcon } else { $ExePath }
$AppUserModelId = 'Oflo.Desktop'
$DisplayVersion = '5.1.0-test.3'
$PkgJson = Join-Path $RepoRoot 'package.json'
if (Test-Path -LiteralPath $PkgJson) {
    try {
        $parsedPkg = Get-Content -LiteralPath $PkgJson -Raw | ConvertFrom-Json
        if ($parsedPkg.version) { $DisplayVersion = [string]$parsedPkg.version }
    } catch { }
}

function Set-ShortcutAppUserModelId {
    param(
        [Parameter(Mandatory = $true)][string]$ShortcutPath,
        [Parameter(Mandatory = $true)][string]$AppId
    )
    if (-not ('OffloadShellShortcut' -as [type])) {
        $cs = @'
using System;
using System.Runtime.InteropServices;
using System.Runtime.InteropServices.ComTypes;

public static class OffloadShellShortcut {
    [ComImport, Guid("00021401-0000-0000-C000-000000000046")]
    private class CShellLink { }

    [ComImport, InterfaceType(ComInterfaceType.InterfaceIsIUnknown), Guid("886D8EEB-8CF2-4446-8D02-CDBA1DBDCF99")]
    private interface IPropertyStore {
        int GetCount(out uint cProps);
        int GetAt(uint iProp, out PropertyKey pkey);
        int GetValue(ref PropertyKey key, out PropVariant pv);
        int SetValue(ref PropertyKey key, ref PropVariant pv);
        int Commit();
    }

    [StructLayout(LayoutKind.Sequential, Pack = 4)]
    private struct PropertyKey {
        public Guid fmtid;
        public uint pid;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct PropVariant {
        public ushort vt;
        public ushort wReserved1;
        public ushort wReserved2;
        public ushort wReserved3;
        public IntPtr ptrVal;
        public IntPtr ptrVal2;
    }

    [DllImport("ole32.dll")]
    private static extern int PropVariantClear(ref PropVariant pvar);

    public static void SetAppUserModelId(string lnkPath, string appId) {
        var link = new CShellLink();
        var persist = (IPersistFile)link;
        persist.Load(lnkPath, 2); // STGM_READWRITE
        var store = (IPropertyStore)link;
        var pkey = new PropertyKey {
            fmtid = new Guid("9F4C2855-9F79-4B39-A8D0-E1D42DE1D5F3"),
            pid = 5
        };
        var pv = new PropVariant {
            vt = 31, // VT_LPWSTR
            ptrVal = Marshal.StringToCoTaskMemUni(appId)
        };
        try {
            Marshal.ThrowExceptionForHR(store.SetValue(ref pkey, ref pv));
            Marshal.ThrowExceptionForHR(store.Commit());
            persist.Save(lnkPath, true);
        } finally {
            PropVariantClear(ref pv);
            Marshal.ReleaseComObject(link);
        }
    }
}
'@
        Add-Type -TypeDefinition $cs -Language CSharp -ErrorAction Stop
    }
    [OffloadShellShortcut]::SetAppUserModelId($ShortcutPath, $AppId)
}

# 1. Clean up stale LocalAideMonitor startup / uninstall entries and register Run key
$runKey = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Run'
if (Get-ItemProperty -Path $runKey -Name 'LocalAideMonitor' -ErrorAction SilentlyContinue) {
    Remove-ItemProperty -Path $runKey -Name 'LocalAideMonitor' -ErrorAction SilentlyContinue
}
Set-ItemProperty -Path $runKey -Name 'Oflo' -Value "`"$ExePath`" --minimized"
Write-Host "Registered Windows Startup: Oflo -> `"$ExePath`" --minimized"

# 2. (a) Start Menu shortcut: %APPDATA%\Microsoft\Windows\Start Menu\Programs\Offload.lnk
$programsDir = Join-Path $env:APPDATA 'Microsoft\Windows\Start Menu\Programs'
if (-not (Test-Path -LiteralPath $programsDir)) {
    New-Item -ItemType Directory -Path $programsDir -Force | Out-Null
}
foreach ($staleName in @('Oflo.lnk', 'LocalAideMonitor.lnk')) {
    $staleLnk = Join-Path $programsDir $staleName
    if (Test-Path -LiteralPath $staleLnk) {
        Remove-Item -LiteralPath $staleLnk -Force -ErrorAction SilentlyContinue
    }
}
$shortcutPath = Join-Path $programsDir 'Oflo.lnk'
$wsh = New-Object -ComObject WScript.Shell
$lnk = $wsh.CreateShortcut($shortcutPath)
$lnk.TargetPath = $ExePath
$lnk.WorkingDirectory = $InstallDir
$lnk.Description = 'Oflo — Local GPU AI Offloading & Training'
$lnk.IconLocation = "$IconPath,0"
$lnk.Save()
try {
    Set-ShortcutAppUserModelId -ShortcutPath $shortcutPath -AppId $AppUserModelId
} catch {
    Write-Warning "Could not stamp AppUserModelID on ${shortcutPath}: $_"
}
Write-Host "Registered Start Menu shortcut: $shortcutPath (AppUserModelID=$AppUserModelId)"

# 2. (b) Refresh existing Taskbar pin target/icon in place without unpinning
$taskbarDir = Join-Path $env:APPDATA 'Microsoft\Internet Explorer\Quick Launch\User Pinned\TaskBar'
foreach ($pinName in @('Oflo.lnk', 'Offload.lnk')) {
    $pinPath = Join-Path $taskbarDir $pinName
    if (Test-Path -LiteralPath $pinPath) {
        try {
            $pin = $wsh.CreateShortcut($pinPath)
            $pin.TargetPath = $ExePath
            $pin.WorkingDirectory = $InstallDir
            $pin.Description = 'Oflo — Local GPU AI Offloading & Training'
            $pin.IconLocation = "$IconPath,0"
            $pin.Save()
            try { Set-ShortcutAppUserModelId -ShortcutPath $pinPath -AppId $AppUserModelId } catch { }
            Write-Host "Refreshed Taskbar pin shortcut: $pinPath -> $ExePath"
        } catch {
            Write-Warning "Could not refresh Taskbar pin ${pinPath}: $_"
        }
    }
}

# 3. (b) Windows App Paths (Offload.exe and Oflo.exe)
foreach ($aliasExe in @('Offload.exe', 'Oflo.exe')) {
    $appPathKey = "HKCU:\Software\Microsoft\Windows\CurrentVersion\App Paths\$aliasExe"
    if (-not (Test-Path -LiteralPath $appPathKey)) {
        New-Item -Path $appPathKey -Force | Out-Null
    }
    Set-ItemProperty -Path $appPathKey -Name '(Default)' -Value $ExePath
    Set-ItemProperty -Path $appPathKey -Name 'Path' -Value $InstallDir
}
Write-Host "Registered Windows App Paths: Offload.exe & Oflo.exe -> $ExePath"

# 4. (c) Windows Apps / Uninstall entry (clean up stale LocalAideMonitor key)
$staleUninstall = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\LocalAideMonitor'
if (Test-Path -LiteralPath $staleUninstall) {
    Remove-Item -LiteralPath $staleUninstall -Recurse -Force -ErrorAction SilentlyContinue
}
$uninstallKey = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\Oflo'
if (-not (Test-Path -LiteralPath $uninstallKey)) {
    New-Item -Path $uninstallKey -Force | Out-Null
}
Set-ItemProperty -Path $uninstallKey -Name 'DisplayName' -Value 'Oflo'
Set-ItemProperty -Path $uninstallKey -Name 'DisplayIcon' -Value "$ExePath,0"
Set-ItemProperty -Path $uninstallKey -Name 'Publisher' -Value 'Oflo'
Set-ItemProperty -Path $uninstallKey -Name 'DisplayVersion' -Value $DisplayVersion
Set-ItemProperty -Path $uninstallKey -Name 'InstallLocation' -Value $InstallDir
New-ItemProperty -Path $uninstallKey -Name 'NoModify' -Value 1 -PropertyType DWord -Force | Out-Null
New-ItemProperty -Path $uninstallKey -Name 'NoRepair' -Value 1 -PropertyType DWord -Force | Out-Null
Write-Host "Registered Windows Apps entry: Oflo v$DisplayVersion ($uninstallKey)"

# 5. Add LAN inbound firewall rules when elevated (used in GPU SERVER / cluster mode)
$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
$ensureFw = Join-Path $PSScriptRoot 'ensure-oflo-firewall.ps1'
if ($isAdmin) {
    if (Test-Path -LiteralPath $ensureFw) {
        & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $ensureFw
        if ($LASTEXITCODE -ne 0) {
            Write-Warning "ensure-oflo-firewall.ps1 exited with code $LASTEXITCODE."
        }
    } else {
        $privateSubnets = @('10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16', '169.254.0.0/16')
        $rules = @(
            @{ Name = 'Oflo Router LAN TCP 11434'; Proto = 'TCP'; Port = 11434 },
            @{ Name = 'Oflo Control LAN TCP 11435'; Proto = 'TCP'; Port = 11435 },
            @{ Name = 'Oflo Engine LAN TCP 11436'; Proto = 'TCP'; Port = 11436 },
            @{ Name = 'Oflo Discovery LAN UDP 11437'; Proto = 'UDP'; Port = 11437 },
            @{ Name = 'Oflo Cluster Control LAN TCP 11438'; Proto = 'TCP'; Port = 11438 },
            @{ Name = 'Oflo Cluster RPC LAN TCP 50052'; Proto = 'TCP'; Port = 50052 }
        )
        foreach ($r in $rules) {
            $existingRule = Get-NetFirewallRule -DisplayName $r.Name -ErrorAction SilentlyContinue
            if (-not $existingRule) {
                New-NetFirewallRule -DisplayName $r.Name -Direction Inbound -Protocol $r.Proto -LocalPort $r.Port -RemoteAddress $privateSubnets -Action Allow -Profile Private | Out-Null
                Write-Host "Added Windows Firewall inbound rule: $($r.Name) (RFC1918 + 169.254/16 on Private profile)."
            } else {
                Set-NetFirewallRule -DisplayName $r.Name -Profile Private -Action Allow -ErrorAction SilentlyContinue | Out-Null
                $existingRule | Get-NetFirewallAddressFilter -ErrorAction SilentlyContinue | Set-NetFirewallAddressFilter -RemoteAddress $privateSubnets -ErrorAction SilentlyContinue | Out-Null
            }
        }
    }
} else {
    Write-Host "Note: When running this PC as an Oflo GPU SERVER, run this script once as Administrator (or run scripts/ensure-oflo-firewall.ps1) so LAN Client PCs can connect on TCP 11434/11435/11436/11438/50052 and UDP 11437."
}
