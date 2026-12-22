<#
.SYNOPSIS
    Restore qwen4-35b-a3b:iq4xs to the frozen base snapshot or a prior versioned adapter (vN).
.EXAMPLE
    .\rollback.ps1 -Version base
    .\rollback.ps1 -Version v1
#>
param(
    [Parameter(Mandatory = $true)]
    [ValidatePattern('^(base|v\d+)$')]
    [string]$Version,
    [string]$LiveTag = 'qwen4-35b-a3b:iq4xs',
    [string]$BaseTag = 'qwen4-35b-a3b:iq4xs-base',
    [string]$RootDir = 'A:\qwen4-lora',
    [string]$OllamaUrl = 'http://127.0.0.1:11434',
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'

function Get-OllamaTags {
    $resp = Invoke-RestMethod -Uri "$($OllamaUrl.TrimEnd('/'))/api/tags" -Method Get -TimeoutSec 15
    if ($resp -and $resp.models) {
        return @($resp.models | ForEach-Object { [string]$_.name })
    }
    return @()
}

function Update-ActiveVersion([string]$Ver) {
    $stateDir = Join-Path $RootDir 'state'
    if (-not (Test-Path -LiteralPath $stateDir)) {
        New-Item -ItemType Directory -Path $stateDir -Force | Out-Null
    }
    $statusPath = Join-Path $stateDir 'training-status.json'
    $obj = @{}
    if (Test-Path -LiteralPath $statusPath) {
        try {
            $parsed = Get-Content -LiteralPath $statusPath -Raw -Encoding UTF8 | ConvertFrom-Json
            foreach ($prop in $parsed.PSObject.Properties) {
                $obj[$prop.Name] = $prop.Value
            }
        } catch { }
    }
    $obj['activeVersion'] = $Ver
    $obj['lastResult'] = "rollback:$Ver"
    $obj['updatedUtc'] = [DateTimeOffset]::UtcNow.ToString('o')
    $json = ($obj | ConvertTo-Json -Depth 6)
    $utf8 = New-Object System.Text.UTF8Encoding $false
    [System.IO.File]::WriteAllText($statusPath, $json + "`n", $utf8)
}

$tags = Get-OllamaTags
if ($tags -notcontains $BaseTag) {
    throw "Base snapshot tag '$BaseTag' not found in Ollama. Run eval_and_promote.py --baseline-only first."
}

if ($Version -eq 'base') {
    Write-Host "Rolling back '$LiveTag' to '$BaseTag'..."
    if (-not $DryRun) {
        & ollama cp $BaseTag $LiveTag
        if ($LASTEXITCODE -ne 0) { throw "ollama cp failed with exit code $LASTEXITCODE" }
        Update-ActiveVersion 'base'
    } else {
        Write-Host "[DryRun] Would run: ollama cp $BaseTag $LiveTag"
    }
    Write-Host "Rollback to 'base' complete."
    exit 0
}

$adapterDir = Join-Path (Join-Path $RootDir 'adapters') $Version
$modelfilePath = Join-Path $adapterDir 'Modelfile'
$adapterGguf = Join-Path $adapterDir 'adapter.gguf'

if (-not (Test-Path -LiteralPath $adapterDir)) {
    throw "Adapter version directory not found: $adapterDir"
}

$tempModelfile = $null
try {
    if (Test-Path -LiteralPath $modelfilePath) {
        $mfToUse = $modelfilePath
    } elseif (Test-Path -LiteralPath $adapterGguf) {
        $tempModelfile = Join-Path $env:TEMP "rollback-$Version-$([Guid]::NewGuid().ToString('N').Substring(0,8)).Modelfile"
        $mfContent = "FROM $BaseTag`nADAPTER $adapterGguf`n"
        $utf8 = New-Object System.Text.UTF8Encoding $false
        [System.IO.File]::WriteAllText($tempModelfile, $mfContent, $utf8)
        $mfToUse = $tempModelfile
    } else {
        throw "Neither Modelfile nor adapter.gguf found in $adapterDir"
    }

    Write-Host "Restoring '$LiveTag' from adapter '$Version' using $mfToUse..."
    if (-not $DryRun) {
        & ollama create $LiveTag -f $mfToUse
        if ($LASTEXITCODE -ne 0) { throw "ollama create failed with exit code $LASTEXITCODE" }
        Update-ActiveVersion $Version
    } else {
        Write-Host "[DryRun] Would run: ollama create $LiveTag -f $mfToUse"
    }
    Write-Host "Rollback to '$Version' complete."
} finally {
    if ($tempModelfile -and (Test-Path -LiteralPath $tempModelfile)) {
        Remove-Item -LiteralPath $tempModelfile -Force -ErrorAction SilentlyContinue
    }
}
exit 0
