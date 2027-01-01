#Requires -Version 5.1
param(
    [switch]$Init,
    [switch]$Verify,
    [string]$RepoRoot = '',
    [string]$ManifestPath = ''
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

if ([string]::IsNullOrWhiteSpace($RepoRoot)) {
    $RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
} else {
    $RepoRoot = (Resolve-Path $RepoRoot).Path
}

if ([string]::IsNullOrWhiteSpace($ManifestPath)) {
    $ManifestPath = Join-Path $env:TEMP 'offload-frontend-freeze-manifest.json'
}

function Get-RelPosixPath {
    param([string]$Root, [string]$FullPath)
    $rootNorm = $Root.TrimEnd('\', '/') + '\'
    $rel = $FullPath.Substring($rootNorm.Length)
    return ($rel -replace '\\', '/')
}

function Test-IsFrozenPath {
    param([string]$RelPosix)
    if ($RelPosix -like '*.xaml') { return $true }
    $prefixes = @(
        'local-aide/monitor/Assets/',
        'local-aide/monitor/Controls/',
        'local-aide/monitor/Effects/',
        'local-aide/monitor/Motion/',
        'local-aide/monitor/Shaders/',
        'local-aide/monitor/Themes/',
        'local-aide/monitor/Theming/',
        'local-aide/monitor/Views/',
        'local-aide/monitor/Models/',
        'local-aide/monitor/ViewModels/'
    )
    foreach ($p in $prefixes) {
        if ($RelPosix.StartsWith($p, [System.StringComparison]::OrdinalIgnoreCase)) {
            return $true
        }
    }
    $exactPatterns = @(
        'local-aide/monitor/App.xaml*',
        'local-aide/monitor/MainWindow.xaml*',
        'local-aide/monitor/LossHistoryWindow.xaml*',
        'local-aide/monitor/MiniBarWindow.xaml*',
        'local-aide/monitor/Services/NativeGraphEngine.cs'
    )
    foreach ($pat in $exactPatterns) {
        if ($RelPosix -like $pat) {
            return $true
        }
    }
    return $false
}

function Get-FrozenFileMap {
    param([string]$Root)
    $map = New-Object 'System.Collections.Generic.SortedDictionary[string, object]' ([System.StringComparer]::OrdinalIgnoreCase)
    $skipRegex = '\\(\.git|target|bin|obj|node_modules|\.venv|venv|__pycache__|dist|dist-node|dist-stage|release-dist|unsloth_compiled_cache)\\'
    $allFiles = Get-ChildItem -Path $Root -Recurse -File -ErrorAction SilentlyContinue
    foreach ($f in $allFiles) {
        if ($f.FullName -match $skipRegex) { continue }
        $rel = Get-RelPosixPath -Root $Root -FullPath $f.FullName
        if (Test-IsFrozenPath -RelPosix $rel) {
            $hash = (Get-FileHash -Path $f.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
            $map[$rel] = [ordered]@{
                sha256 = $hash
                bytes  = [int64]$f.Length
            }
        }
    }
    return $map
}

function Test-StaticInvariants {
    param([string]$Root)
    $errors = New-Object 'System.Collections.Generic.List[string]'

    # 1. AGENTS.md strictly < 20 lines
    $agentsPath = Join-Path $Root 'AGENTS.md'
    if (Test-Path $agentsPath) {
        $lineCount = (Get-Content -Path $agentsPath -Encoding UTF8).Count
        if ($lineCount -ge 20) {
            $errors.Add("AGENTS.md has $lineCount lines (must be strictly < 20)")
        }
    }

    # 2. rust-engine Cargo.toml must preserve panic = "unwind"
    $reCargo = Join-Path $Root 'local-aide\monitor\rust-engine\Cargo.toml'
    if (Test-Path $reCargo) {
        $reText = Get-Content -Path $reCargo -Raw -Encoding UTF8
        if ($reText -notmatch 'panic\s*=\s*"unwind"') {
            $errors.Add('local-aide/monitor/rust-engine/Cargo.toml must retain panic = "unwind"')
        }
    }

    # 3. rust-engine lib.rs must export all 9 ABI v1 symbols + JSTACK_ABI_VERSION = 1
    $reLib = Join-Path $Root 'local-aide\monitor\rust-engine\src\lib.rs'
    if (Test-Path $reLib) {
        $libText = Get-Content -Path $reLib -Raw -Encoding UTF8
        $requiredSymbols = @(
            'jstack_engine_abi_version',
            'jstack_engine_version',
            'jstack_free_string',
            'jstack_graph_open',
            'jstack_graph_close',
            'jstack_graph_sync_and_project',
            'jstack_telemetry_open',
            'jstack_telemetry_close',
            'jstack_telemetry_poll'
        )
        foreach ($sym in $requiredSymbols) {
            if ($libText -notmatch ("fn\s+" + [regex]::Escape($sym) + "\b")) {
                $errors.Add("Missing required FFI export '$sym' in local-aide/monitor/rust-engine/src/lib.rs")
            }
        }
        if ($libText -notmatch 'JSTACK_ABI_VERSION\s*:\s*u32\s*=\s*1\b') {
            $errors.Add('JSTACK_ABI_VERSION must remain 1 in local-aide/monitor/rust-engine/src/lib.rs')
        }
    }

    return $errors.ToArray()
}

if (-not $Init -and -not $Verify) {
    $Verify = $true
}

if ($Init) {
    $invErrors = @(Test-StaticInvariants -Root $RepoRoot)
    if ($invErrors.Count -gt 0) {
        foreach ($e in $invErrors) { Write-Error $e }
        exit 1
    }
    $frozen = Get-FrozenFileMap -Root $RepoRoot
    $filesObj = [ordered]@{}
    foreach ($kv in $frozen.GetEnumerator()) {
        $filesObj[$kv.Key] = $kv.Value
    }
    $manifest = [ordered]@{
        schemaVersion = 1
        capturedUtc   = [DateTimeOffset]::UtcNow.ToString('o')
        fileCount     = $frozen.Count
        files         = $filesObj
    }
    $parentDir = Split-Path -Path $ManifestPath -Parent
    if (-not [string]::IsNullOrWhiteSpace($parentDir) -and -not (Test-Path $parentDir)) {
        New-Item -ItemType Directory -Path $parentDir -Force | Out-Null
    }
    $json = $manifest | ConvertTo-Json -Depth 6
    [System.IO.File]::WriteAllText($ManifestPath, $json, (New-Object System.Text.UTF8Encoding($false)))
    Write-Output "FRONTEND_FREEZE_INIT OK files=$($frozen.Count) manifest=$ManifestPath"
    exit 0
}

if ($Verify) {
    if (-not (Test-Path $ManifestPath)) {
        Write-Error "Frontend freeze manifest not found: $ManifestPath"
        exit 1
    }
    $raw = Get-Content -Path $ManifestPath -Raw -Encoding UTF8
    $expected = $raw | ConvertFrom-Json
    $current = Get-FrozenFileMap -Root $RepoRoot

    $expectedMap = @{}
    foreach ($p in $expected.files.PSObject.Properties) {
        $expectedMap[$p.Name] = $p.Value
    }

    $violations = New-Object 'System.Collections.Generic.List[string]'

    foreach ($k in $expectedMap.Keys) {
        if (-not $current.ContainsKey($k)) {
            $violations.Add("DELETED frozen file: $k")
        } else {
            $expHash = $expectedMap[$k].sha256
            $curHash = $current[$k].sha256
            if ($expHash -ne $curHash) {
                $violations.Add("MODIFIED frozen file: $k (expected=$expHash actual=$curHash)")
            }
        }
    }

    foreach ($k in $current.Keys) {
        if (-not $expectedMap.ContainsKey($k)) {
            $violations.Add("ADDED frozen file: $k")
        }
    }

    $invErrors = @(Test-StaticInvariants -Root $RepoRoot)
    foreach ($e in $invErrors) {
        $violations.Add("INVARIANT: $e")
    }

    if ($violations.Count -gt 0) {
        Write-Output "FRONTEND_FREEZE_VERIFY FAIL violations=$($violations.Count)"
        foreach ($v in $violations) { Write-Output "  - $v" }
        exit 1
    }

    Write-Output "FRONTEND_FREEZE_VERIFY OK files=$($current.Count) violations=0"
    exit 0
}
