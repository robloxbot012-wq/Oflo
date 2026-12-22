[CmdletBinding()]
param(
    [switch]$Recreate,
    [string]$BasePython = (Join-Path $env:LOCALAPPDATA "Programs\Python\Python312\python.exe"),
    [string]$VenvDir = "A:\qwen4-lora\.venv"
)

$ErrorActionPreference = "Stop"

# Strip any Cua mount path from PATH to prevent [WinError 448] untrusted mount point in pip
$env:PATH = (($env:PATH -split ';') | Where-Object { $_ -and ($_ -notmatch 'Cua') }) -join ';'
$env:PIP_NO_WARN_SCRIPT_LOCATION = "1"
$env:PIP_DISABLE_PIP_VERSION_CHECK = "1"
$env:PYTHONUTF8 = "1"

if (-not (Test-Path $BasePython)) {
    throw "Base Python 3.12 interpreter not found at: $BasePython"
}

Write-Output "[setup-venv] Base Python: $BasePython"
& $BasePython --version

if ($Recreate -and (Test-Path $VenvDir)) {
    Write-Output "[setup-venv] Removing existing venv at $VenvDir ..."
    Remove-Item -Recurse -Force $VenvDir
}

if (-not (Test-Path (Join-Path $VenvDir "Scripts\python.exe"))) {
    Write-Output "[setup-venv] Creating isolated venv at $VenvDir ..."
    & $BasePython -m venv $VenvDir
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

Write-Output "[setup-venv] Installing PyTorch 2.11.0+cu128 + torchvision 0.26.0+cu128 ..."
Invoke-Pip @(
    "install",
    "torch==2.11.0+cu128",
    "torchvision==0.26.0+cu128",
    "--index-url", "https://download.pytorch.org/whl/cu128"
)

# Pin CUDA torch wheels via constraints so subsequent packages cannot downgrade/replace with CPU torch
$ConstraintsPath = Join-Path $VenvDir "torch-constraints.txt"
@"
torch==2.11.0+cu128
torchvision==0.26.0+cu128
"@ | Set-Content -Path $ConstraintsPath -Encoding ASCII

Write-Output "[setup-venv] Installing Unsloth >=2026.12.8 and QLoRA/GGUF dependencies ..."
Invoke-Pip @(
    "install",
    "-c", $ConstraintsPath,
    "--extra-index-url", "https://download.pytorch.org/whl/cu128",
    "triton-windows==3.8.0.post28",
    "xformers==0.0.35",
    "torchao==0.18.0",
    "unsloth>=2026.12.8",
    "unsloth_zoo>=2026.12.6",
    "trl",
    "peft",
    "bitsandbytes",
    "accelerate",
    "gguf>=0.17.0",
    "datasets>=4.7.0,<5.0.0",
    "huggingface_hub",
    "sentencepiece",
    "protobuf",
    "tiktoken",
    "xgrammar",
    "psutil",
    "hf_transfer"
)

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
}
import unsloth
import unsloth_zoo
import transformers
import trl
import peft
import gguf
import bitsandbytes
import datasets
import psutil
import triton
import xformers
info["packages"] = {
    "unsloth": getattr(unsloth, "__version__", "unknown"),
    "unsloth_zoo": getattr(unsloth_zoo, "__version__", "unknown"),
    "transformers": transformers.__version__,
    "trl": trl.__version__,
    "peft": peft.__version__,
    "gguf": getattr(gguf, "__version__", "installed"),
    "bitsandbytes": bitsandbytes.__version__,
    "datasets": datasets.__version__,
    "psutil": psutil.__version__,
    "triton": getattr(triton, "__version__", "installed"),
    "xformers": getattr(xformers, "__version__", "installed"),
}
print("VENV_VERIFY_JSON=" + json.dumps(info, indent=2))
if not info["cuda_available"] or not info["torch_cuda"]:
    sys.exit(2)
'@
& { $verifyCode | & $VenvPy - }
if ($LASTEXITCODE -ne 0) {
    throw "Post-install verification failed with exit code $LASTEXITCODE"
}

Write-Output "[setup-venv] SUCCESS: A:\qwen4-lora\.venv is ready."
