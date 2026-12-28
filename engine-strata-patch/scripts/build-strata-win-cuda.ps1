param(
    [string]$UpstreamTag = "b13642",
    [string]$UpstreamCommit = "b580dc116e822c85138c7dfcfc396ec60645cb23",
    [string]$WorkDir = "",
    [string]$OutDir = "",
    [string]$CudaArch = "89;100;120",
    [switch]$VerifyPatchesOnly
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$PatchDir = Join-Path $RepoRoot "engine-strata-patch\patches"
if (-not $WorkDir) { $WorkDir = Join-Path $env:TEMP "oflo-strata-llama-build" }
if (-not $OutDir) { $OutDir = Join-Path $RepoRoot "local-aide\engine\strata" }

$patches = @(
    (Join-Path $PatchDir "0001-strata-per-device-moe-cache-and-metrics.patch"),
    (Join-Path $PatchDir "0002-strata-cuda-mailbox-generic-moe.patch")
)
foreach ($p in $patches) {
    if (-not (Test-Path $p)) { throw "Missing patch file: $p" }
}

if (Test-Path $WorkDir) { Remove-Item -Recurse -Force $WorkDir }
git clone --depth 1 --branch $UpstreamTag https://github.com/ggml-org/llama.cpp.git $WorkDir
git -C $WorkDir config core.longpaths true
git -C $WorkDir reset --hard $UpstreamCommit

foreach ($p in $patches) {
    Write-Host "[strata] Applying $(Split-Path -Leaf $p)..."
    git -C $WorkDir apply --check $p
    if ($LASTEXITCODE -ne 0) { throw "git apply --check failed for $p" }
    git -C $WorkDir apply $p
    if ($LASTEXITCODE -ne 0) { throw "git apply failed for $p" }
}

if ($VerifyPatchesOnly) {
    Write-Host "[strata] All patches applied cleanly against $UpstreamTag ($UpstreamCommit)."
    exit 0
}

foreach ($tool in @("cmake", "nvcc")) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        throw "Required build tool '$tool' not found in PATH. Use .github/workflows/build-strata-engine.yml for cloud CUDA builds."
    }
}

$BuildDir = Join-Path $WorkDir "build-strata-cuda"
cmake -S $WorkDir -B $BuildDir -G "Ninja" `
    -DCMAKE_BUILD_TYPE=Release `
    -DGGML_CUDA=ON `
    -DGGML_RPC=ON `
    -DBUILD_SHARED_LIBS=ON `
    -DLLAMA_BUILD_SERVER=ON `
    -DLLAMA_BUILD_TESTS=OFF `
    -DLLAMA_BUILD_EXAMPLES=OFF `
    "-DCMAKE_CUDA_ARCHITECTURES=$CudaArch"
if ($LASTEXITCODE -ne 0) { throw "CMake configure failed" }

cmake --build $BuildDir --config Release --target llama-server rpc-server -j
if ($LASTEXITCODE -ne 0) { throw "CMake build failed" }

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$BinDir = Join-Path $BuildDir "bin"
Get-ChildItem -Path $BinDir -Include "llama-server.exe", "rpc-server.exe", "*.dll" -Recurse | ForEach-Object {
    Copy-Item -Force $_.FullName (Join-Path $OutDir $_.Name)
}
Write-Host "[strata] Staged Strata-accelerated binaries into $OutDir"
