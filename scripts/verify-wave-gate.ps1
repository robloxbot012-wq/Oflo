#Requires -Version 5.1
param(
    [string]$RepoRoot = '',
    [string]$ManifestPath = '',
    [string]$CheckPs51Files = '',
    [string]$AllowedPrefixes = '',
    [string]$BeforeDirtyFileList = ''
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$ps51List = @($CheckPs51Files -split ',' | ForEach-Object { $_.Trim() } | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
$allowedList = @($AllowedPrefixes -split ',' | ForEach-Object { $_.Trim() } | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
$beforeList = @()
if (-not [string]::IsNullOrWhiteSpace($BeforeDirtyFileList) -and (Test-Path $BeforeDirtyFileList)) {
    $beforeList = @(Get-Content -Path $BeforeDirtyFileList -Encoding UTF8 | ForEach-Object { $_.Trim() } | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
}

if ([string]::IsNullOrWhiteSpace($RepoRoot)) {
    $RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
} else {
    $RepoRoot = (Resolve-Path $RepoRoot).Path
}

$errors = New-Object 'System.Collections.Generic.List[string]'

# 1. Run Frontend Freeze + ABI + Static Invariant Guard
$freezeScript = Join-Path $PSScriptRoot 'verify-frontend-freeze.ps1'
if (-not [string]::IsNullOrWhiteSpace($ManifestPath)) {
    $out = & powershell -NoProfile -ExecutionPolicy Bypass -File $freezeScript -Verify -RepoRoot $RepoRoot -ManifestPath $ManifestPath 2>&1
    if ($LASTEXITCODE -ne 0) {
        $errors.Add("Frontend freeze guard failed: $($out -join ' | ')")
    }
}

# 2. PowerShell 5.1 syntax verification via native AST parser
foreach ($rel in $ps51List) {
    $full = if ([System.IO.Path]::IsPathRooted($rel)) { $rel } else { Join-Path $RepoRoot $rel }
    if (-not (Test-Path $full)) {
        $errors.Add("PS 5.1 check missing file: $rel")
        continue
    }
    $tokens = $null
    $parseErrors = $null
    [void][System.Management.Automation.Language.Parser]::ParseFile($full, [ref]$tokens, [ref]$parseErrors)
    if ($parseErrors -and $parseErrors.Count -gt 0) {
        foreach ($pe in $parseErrors) {
            $errors.Add("PS 5.1 parse error in $($rel):L$($pe.Extent.StartLineNumber): $($pe.Message)")
        }
    }
}

# 3. Optional wave ownership check against newly dirty files
if ($allowedList.Count -gt 0) {
    $beforeSet = New-Object 'System.Collections.Generic.HashSet[string]' ([System.StringComparer]::OrdinalIgnoreCase)
    foreach ($b in $beforeList) { [void]$beforeSet.Add(($b -replace '\\', '/')) }

    Push-Location $RepoRoot
    $statusLines = git status --porcelain
    Pop-Location

    foreach ($line in $statusLines) {
        if ([string]::IsNullOrWhiteSpace($line) -or $line.Length -lt 4) { continue }
        $p = ($line.Substring(3).Trim().Trim('"') -replace '\\', '/')
        if ($beforeSet.Contains($p)) { continue }
        $allowed = $false
        foreach ($pref in $allowedList) {
            $prefNorm = ($pref -replace '\\', '/')
            if ($p.StartsWith($prefNorm, [System.StringComparison]::OrdinalIgnoreCase)) {
                $allowed = $true
                break
            }
        }
        if (-not $allowed) {
            $errors.Add("Wave ownership violation: $p is outside AllowedPrefixes")
        }
    }
}

if ($errors.Count -gt 0) {
    Write-Output "WAVE_GATE FAIL errors=$($errors.Count)"
    foreach ($e in $errors) { Write-Output "  - $e" }
    exit 1
}

Write-Output 'WAVE_GATE OK'
exit 0
