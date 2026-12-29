[CmdletBinding()]
param(
    [switch]$Recreate,
    [switch]$CpuOnly,
    [switch]$WithUnsloth,
    [switch]$SkipUnsloth,
    [switch]$SkipGraphify,
    [string]$BasePython = "",
    [string]$VenvDir = ""
)

$ErrorActionPreference = "Stop"

# Strip any Cua mount path from PATH to prevent [WinError 448] untrusted mount point in pip
$env:PATH = (($env:PATH -split ';') | Where-Object { $_ -and ($_ -notmatch 'Cua') }) -join ';'
$env:PIP_NO_WARN_SCRIPT_LOCATION = "1"
$env:PIP_DISABLE_PIP_VERSION_CHECK = "1"
$env:PYTHONUTF8 = "1"

$ScriptDir = if ($PSScriptRoot) { $PSScriptRoot } else { Split-Path -Parent $MyInvocation.MyCommand.Path }
if ([string]::IsNullOrWhiteSpace($VenvDir)) {
    $VenvDir = Join-Path $ScriptDir ".venv"
}

function Resolve-BasePython {
    param([string]$Requested)
    if (-not [string]::IsNullOrWhiteSpace($Requested)) {
        $expanded = [Environment]::ExpandEnvironmentVariables($Requested)
        if ((Test-Path -LiteralPath $expanded) -and ($expanded -notmatch 'WindowsApps')) { return $expanded }
    }
    $candidates = New-Object 'System.Collections.Generic.List[string]'
    foreach ($c in @(
        (Join-Path $env:LOCALAPPDATA "Programs\Python\Python312\python.exe"),
        (Join-Path $env:USERPROFILE "AppData\Local\Programs\Python\Python312\python.exe"),
        "C:\Python312\python.exe",
        "C:\Program Files\Python312\python.exe",
        (Join-Path $env:LOCALAPPDATA "Programs\Python\Python311\python.exe"),
        "C:\Python311\python.exe",
        (Join-Path $env:LOCALAPPDATA "Programs\Python\Python310\python.exe"),
        "C:\Python310\python.exe"
    )) {
        if ($c) { [void]$candidates.Add($c) }
    }
    $pyMgrDir = Join-Path $env:LOCALAPPDATA "Python"
    if (Test-Path -LiteralPath $pyMgrDir) {
        $cores = @(Get-ChildItem -LiteralPath $pyMgrDir -Directory -Filter 'pythoncore-*' -ErrorAction SilentlyContinue)
        # Prefer Python 3.12 > 3.11 > 3.10 for cp312 PyTorch/CUDA/Unsloth wheel compatibility (avoid 3.14).
        foreach ($pref in @('pythoncore-3.12*', 'pythoncore-3.11*', 'pythoncore-3.10*')) {
            foreach ($core in ($cores | Where-Object { $_.Name -like $pref } | Sort-Object Name -Descending)) {
                [void]$candidates.Add((Join-Path $core.FullName "python.exe"))
            }
        }
        foreach ($core in ($cores | Sort-Object Name -Descending)) {
            $p = Join-Path $core.FullName "python.exe"
            if (-not $candidates.Contains($p)) { [void]$candidates.Add($p) }
        }
        [void]$candidates.Add((Join-Path $pyMgrDir "bin\python.exe"))
    }
    foreach ($c in $candidates) {
        if ($c -and ($c -notmatch 'WindowsApps') -and (Test-Path -LiteralPath $c)) { return $c }
    }
    $pyLauncher = Get-Command py -ErrorAction SilentlyContinue
    if ($pyLauncher -and ($pyLauncher.Source -notmatch 'WindowsApps')) {
        foreach ($ver in @("-3.12", "-3.11", "-3.10")) {
            try {
                $found = (& $pyLauncher.Source $ver -c "import sys; print(sys.executable)" 2>$null | Select-Object -First 1)
                if ($found -and ($found.Trim() -notmatch 'WindowsApps') -and (Test-Path -LiteralPath $found.Trim())) { return $found.Trim() }
            } catch {}
        }
    }
    $pyCmd = Get-Command python -ErrorAction SilentlyContinue
    if ($pyCmd -and (Test-Path -LiteralPath $pyCmd.Source) -and ($pyCmd.Source -notmatch 'WindowsApps')) {
        return $pyCmd.Source
    }
    return $null
}

$ResolvedPython = Resolve-BasePython -Requested $BasePython
if (-not $ResolvedPython) {
    $winget = Get-Command winget -ErrorAction SilentlyContinue
    if ($winget) {
        Write-Output "[setup-venv] No local Python found; installing Python 3.12 in user scope (no UAC)..."
        try {
            & $winget.Source install -e --id Python.Python.3.12 --scope user --silent --accept-package-agreements --accept-source-agreements | Out-Host
            $ResolvedPython = Resolve-BasePython -Requested ""
        } catch {
            Write-Warning "[setup-venv] User-scope Python 3.12 auto-install failed: $($_.Exception.Message)"
        }
    }
}
if (-not $ResolvedPython) {
    throw "Python 3.12 interpreter not found. Install it via: winget install -e --id Python.Python.3.12 --scope user"
}

# Detect NVIDIA GPU automatically unless -CpuOnly is set
$HasNvidiaGpu = $false
if (-not $CpuOnly) {
    try {
        $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
        if ($smi) {
            $gpuLine = (& $smi.Source --query-gpu=name --format=csv,noheader 2>$null | Select-Object -First 1)
            if (-not [string]::IsNullOrWhiteSpace($gpuLine)) { $HasNvidiaGpu = $true }
        }
    } catch {}
}

Write-Output "[setup-venv] Base Python : $ResolvedPython"
& $ResolvedPython --version
Write-Output "[setup-venv] Target Venv : $VenvDir"
Write-Output "[setup-venv] CUDA Mode   : $($HasNvidiaGpu -and (-not $CpuOnly))"

if ($Recreate -and (Test-Path -LiteralPath $VenvDir)) {
    Write-Output "[setup-venv] Removing existing venv at $VenvDir ..."
    Remove-Item -Recurse -Force -LiteralPath $VenvDir
}

if (-not (Test-Path -LiteralPath (Join-Path $VenvDir "Scripts\python.exe"))) {
    Write-Output "[setup-venv] Creating isolated venv at $VenvDir ..."
    New-Item -ItemType Directory -Path (Split-Path -Parent $VenvDir) -Force | Out-Null
    & $ResolvedPython -m venv $VenvDir
    if ($LASTEXITCODE -ne 0) { throw "venv creation failed with exit code $LASTEXITCODE" }
} else {
    Write-Output "[setup-venv] Reusing existing venv at $VenvDir"
}

$VenvPy = Join-Path $VenvDir "Scripts\python.exe"
$env:PATH = "$(Join-Path $VenvDir 'Scripts');$env:PATH"

function Invoke-Pip {
    param([string[]]$PipArgs)
    Write-Output ("[setup-venv] pip " + ($PipArgs -join " "))
    & $VenvPy -m pip @PipArgs --no-warn-script-location
    if ($LASTEXITCODE -ne 0) {
        throw "pip failed (exit $LASTEXITCODE): $($PipArgs -join ' ')"
    }
}

Write-Output "[setup-venv] Upgrading pip/setuptools/wheel ..."
Invoke-Pip @("install", "--upgrade", "pip", "setuptools", "wheel")

$ConstraintsPath = Join-Path $VenvDir "torch-constraints.txt"
if ($HasNvidiaGpu -and (-not $CpuOnly)) {
    Write-Output "[setup-venv] Installing PyTorch 2.11.0+cu128 + torchvision 0.26.0+cu128 ..."
    Invoke-Pip @(
        "install",
        "torch==2.11.0+cu128",
        "torchvision==0.26.0+cu128",
        "--index-url", "https://download.pytorch.org/whl/cu128"
    )
    @"
torch==2.11.0+cu128
torchvision==0.26.0+cu128
"@ | Set-Content -Path $ConstraintsPath -Encoding ASCII
} else {
    Write-Output "[setup-venv] Installing CPU PyTorch (no NVIDIA GPU detected or -CpuOnly specified) ..."
    Invoke-Pip @("install", "torch", "torchvision")
    "" | Set-Content -Path $ConstraintsPath -Encoding ASCII
}

$ReqFile = Join-Path $ScriptDir "requirements-training.txt"
if (Test-Path -LiteralPath $ReqFile) {
    Write-Output "[setup-venv] Installing training dependencies from $ReqFile ..."
    $pipReqArgs = @("install", "-r", $ReqFile)
    if ($HasNvidiaGpu -and (-not $CpuOnly)) {
        $pipReqArgs = @("install", "-c", $ConstraintsPath, "--extra-index-url", "https://download.pytorch.org/whl/cu128", "-r", $ReqFile)
    }
    Invoke-Pip $pipReqArgs
} else {
    Write-Output "[setup-venv] Installing core transformers/peft/trl/accelerate/bitsandbytes/datasets stack ..."
    $corePkgs = @(
        "transformers>=4.49.0", "peft>=0.14.0", "trl>=0.15.0", "accelerate>=1.3.0",
        "bitsandbytes>=0.45.0", "datasets>=3.2.0,<5.0.0", "safetensors>=0.4.5", "zstandard>=0.23.0",
        "huggingface_hub>=0.28.0", "hf_transfer>=0.1.8", "sentencepiece", "protobuf",
        "tiktoken", "gguf>=0.17.0", "numpy", "psutil", "triton-windows>=3.8.0"
    )
    if ($HasNvidiaGpu -and (-not $CpuOnly)) {
        Invoke-Pip (@("install", "-c", $ConstraintsPath, "--extra-index-url", "https://download.pytorch.org/whl/cu128") + $corePkgs)
    } else {
        Invoke-Pip (@("install") + $corePkgs)
    }
}

$installUnsloth = ($WithUnsloth -or (-not $SkipUnsloth)) -and $HasNvidiaGpu -and (-not $CpuOnly)
if ($installUnsloth) {
    Write-Output "[setup-venv] Ensuring Unsloth + unsloth_zoo + gguf Direct-GGUF QLoRA stack is installed ..."
    try {
        Invoke-Pip @(
            "install",
            "-c", $ConstraintsPath,
            "--extra-index-url", "https://download.pytorch.org/whl/cu128",
            "gguf>=0.17.0",
            "unsloth>=2026.12.8",
            "unsloth_zoo>=2026.12.6"
        )
    } catch {
        Write-Warning "[setup-venv] Unsloth Direct-GGUF install did not complete ($($_.Exception.Message)); native PyTorch CUDA + PEFT backend remains ready."
    }
}

if (-not $SkipGraphify) {
    $repoRoot = Split-Path -Parent (Split-Path -Parent $ScriptDir)
    $graphifyDir = Join-Path $repoRoot "graphify"
    if (Test-Path -LiteralPath (Join-Path $graphifyDir "pyproject.toml")) {
        Write-Output "[setup-venv] Installing bundled Graphify AST engine from $graphifyDir ..."
        try {
            Invoke-Pip @("install", "--no-build-isolation", "-e", $graphifyDir)
        } catch {
            try {
                Invoke-Pip @("install", "-e", $graphifyDir)
            } catch {
                Write-Warning "[setup-venv] Bundled Graphify install skipped: $($_.Exception.Message)"
            }
        }
    }
}

Write-Output "[setup-venv] Verifying CUDA, BF16, and core imports ..."
$verifyCode = @'
import sys, json
import torch
info = {
    "python": sys.version.split()[0],
    "torch": torch.__version__,
    "torch_cuda": torch.version.cuda,
    "cuda_available": torch.cuda.is_available(),
    "bf16_supported": bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "packages": {},
}
for pkg in ("transformers", "trl", "peft", "accelerate", "bitsandbytes", "datasets", "safetensors", "zstandard", "gguf", "psutil", "triton", "unsloth", "graphify"):
    try:
        mod = __import__(pkg)
        info["packages"][pkg] = getattr(mod, "__version__", "installed")
    except Exception:
        info["packages"][pkg] = None
print(json.dumps(info, indent=2))
'@

$tmpVerify = Join-Path $VenvDir "verify_imports.py"
Set-Content -Path $tmpVerify -Value $verifyCode -Encoding UTF8
& $VenvPy $tmpVerify
if ($LASTEXITCODE -ne 0) { throw "Import verification failed (exit $LASTEXITCODE)" }
Remove-Item -Force -LiteralPath $tmpVerify -ErrorAction SilentlyContinue

Write-Output "[setup-venv] SUCCESS: Oflo training venv ready at $VenvDir"
