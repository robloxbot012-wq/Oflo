# Oflo v8 Dual-Track Blackwell CUDA AOT Fatbin Builder (PowerShell 5.1)
# Configures & builds cuda/CMakeLists.txt with Ninja + MSVC host compiler, producing
# multi-arch AOT fatbins under cuda/build/fatbins/{common,sm120,sm100,sm8x}/ and auditing
# sm_120 SASS for zero tcgen05/TMEM leakage.

param(
    [string]$BuildDir = "",
    [switch]$Clean,
    [switch]$SkipSassAudit
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$CudaDir   = Split-Path -Parent $ScriptDir
if ([string]::IsNullOrWhiteSpace($BuildDir)) {
    $BuildDir = Join-Path $CudaDir "build"
}

# Locate VS 2022 Build Tools vcvars64.bat
$vcvarsCandidates = @(
    "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
    "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
    "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat",
    "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"
)
$vcvars = $vcvarsCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $vcvars) {
    throw "Visual Studio 2022 vcvars64.bat not found."
}

# Refresh PATH with user-space %LOCALAPPDATA%\oflo-toolchain AND standard system CUDA/CMake/Ninja paths
$extraPaths = @()

$userToolchain = Join-Path $env:LOCALAPPDATA "oflo-toolchain"
if (Test-Path $userToolchain) {
    $userCuda = Get-ChildItem $userToolchain -Directory -Filter "cuda-*" -ErrorAction SilentlyContinue | Sort-Object Name -Descending | Select-Object -First 1
    if ($userCuda) {
        $extraPaths += (Join-Path $userCuda.FullName "bin")
        $env:CUDA_PATH = $userCuda.FullName
        $env:CUDAToolkit_ROOT = $userCuda.FullName
    }
    $userCmakeExe = Get-ChildItem (Join-Path $userToolchain "cmake") -Recurse -Filter "cmake.exe" -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($userCmakeExe) { $extraPaths += $userCmakeExe.DirectoryName }
    $userNinjaDir = Join-Path $userToolchain "ninja"
    if (Test-Path (Join-Path $userNinjaDir "ninja.exe")) { $extraPaths += $userNinjaDir }
}

$cudaRoot = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA"
if ((Test-Path $cudaRoot) -and (-not $env:CUDA_PATH)) {
    $latestCuda = Get-ChildItem $cudaRoot -Directory | Sort-Object Name -Descending | Select-Object -First 1
    if ($latestCuda) {
        $extraPaths += (Join-Path $latestCuda.FullName "bin")
        $extraPaths += (Join-Path $latestCuda.FullName "bin\x64")
        $env:CUDA_PATH = $latestCuda.FullName
        $env:CUDAToolkit_ROOT = $latestCuda.FullName
    }
}
$cmakeBin = "C:\Program Files\CMake\bin"
if (Test-Path $cmakeBin) { $extraPaths += $cmakeBin }

$wingetLinks = Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Links"
if (Test-Path $wingetLinks) { $extraPaths += $wingetLinks }

$wingetPkgs = Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Packages"
if (Test-Path $wingetPkgs) {
    $ninjaExe = Get-ChildItem $wingetPkgs -Recurse -Filter "ninja.exe" -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($ninjaExe) { $extraPaths += $ninjaExe.DirectoryName }
}

if ($extraPaths.Count -gt 0) {
    $env:PATH = ($extraPaths -join ";") + ";" + $env:PATH
}

# Import MSVC x64 environment into current PowerShell process
$envDump = & cmd.exe /c "`"$vcvars`" >nul 2>&1 && set"
if ($LASTEXITCODE -ne 0) {
    throw "vcvars64.bat failed with exit code $LASTEXITCODE"
}
foreach ($line in $envDump) {
    $idx = $line.IndexOf("=")
    if ($idx -gt 0) {
        $k = $line.Substring(0, $idx)
        $v = $line.Substring($idx + 1)
        [System.Environment]::SetEnvironmentVariable($k, $v, "Process")
    }
}

$nvcc  = (Get-Command nvcc  -ErrorAction Stop).Source
$cmake = (Get-Command cmake -ErrorAction Stop).Source
$ninja = (Get-Command ninja -ErrorAction Stop).Source
Write-Host "[oflo-cuda-build] nvcc  = $nvcc"
Write-Host "[oflo-cuda-build] cmake = $cmake"
Write-Host "[oflo-cuda-build] ninja = $ninja"

if ($Clean -and (Test-Path $BuildDir)) {
    Remove-Item -Recurse -Force $BuildDir
}

# Drop a CMake cache generated on another machine or source tree. A committed
# Windows cache otherwise makes Linux/macOS and relocated checkouts fail immediately.
$cacheFile = Join-Path $BuildDir "CMakeCache.txt"
if (Test-Path -LiteralPath $cacheFile) {
    $cacheText = Get-Content -LiteralPath $cacheFile -Raw
    $cudaDirFull = [System.IO.Path]::GetFullPath($CudaDir)
    $cudaDirUnix = $cudaDirFull.Replace('\', '/')
    $cacheHomeMatch = [regex]::Match($cacheText, '(?m)^CMAKE_HOME_DIRECTORY:INTERNAL=(.+)$')
    $cacheDirMatch = [regex]::Match($cacheText, '(?m)^# For build in directory: (.+)$')
    $homeOk = $false
    if ($cacheHomeMatch.Success) {
        $cachedHome = $cacheHomeMatch.Groups[1].Value.Trim().TrimEnd('\', '/')
        $homeOk = ($cachedHome -ieq $cudaDirFull.TrimEnd('\', '/')) -or ($cachedHome -ieq $cudaDirUnix.TrimEnd('/'))
    }
    $buildDirFull = [System.IO.Path]::GetFullPath($BuildDir)
    $buildOk = $true
    if ($cacheDirMatch.Success) {
        $cachedBuild = $cacheDirMatch.Groups[1].Value.Trim().TrimEnd('\', '/')
        $buildOk = ($cachedBuild -ieq $buildDirFull.TrimEnd('\', '/')) -or ($cachedBuild -ieq $buildDirFull.Replace('\', '/').TrimEnd('/'))
    }
    if (-not $homeOk -or -not $buildOk) {
        Write-Warning "[oflo-cuda-build] Removing stale CMake cache in $BuildDir (generated for a different source/build path)."
        Remove-Item -Recurse -Force $BuildDir
    }
}

& $cmake -S $CudaDir -B $BuildDir -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="$nvcc"
if ($LASTEXITCODE -ne 0) {
    throw "CMake configure failed with exit code $LASTEXITCODE"
}

& $cmake --build $BuildDir --target oflo_kernels
if ($LASTEXITCODE -ne 0) {
    throw "CMake/Ninja fatbin build failed with exit code $LASTEXITCODE"
}

$fatbins = Get-ChildItem (Join-Path $BuildDir "fatbins") -Recurse -Filter "*.fatbin"
Write-Host "[oflo-cuda-build] Built $($fatbins.Count) AOT fatbins under $(Join-Path $BuildDir 'fatbins')"

# Strict Dual-Track Blackwell Purity Audit: assert ZERO tcgen05 / TMEM in sm120 fatbins!
if (-not $SkipSassAudit) {
    $cuobjdump = Get-Command cuobjdump -ErrorAction SilentlyContinue
    if (-not $cuobjdump) {
        throw "cuobjdump not found on PATH; cannot run sm120 SASS purity audit. Install the CUDA cuobjdump component or pass -SkipSassAudit."
    }
    $sm120Dir = Join-Path $BuildDir "fatbins\sm120"
    if (-not (Test-Path -LiteralPath $sm120Dir)) {
        throw "sm120 fatbin directory not found at $sm120Dir"
    }
    $sm120Fatbins = @(Get-ChildItem -LiteralPath $sm120Dir -Filter "*.fatbin")
    if ($sm120Fatbins.Count -eq 0) {
        throw "No sm120 fatbins found under $sm120Dir"
    }
    foreach ($fb in $sm120Fatbins) {
        $sass = & $cuobjdump.Source --dump-sass $fb.FullName 2>&1 | Out-String
        if ($sass -match "(?i)tcgen05|UTCMMA|TMEM") {
            throw "BLACKWELL PURITY VIOLATION: datacenter tcgen05/TMEM instruction found in sm120 fatbin $($fb.Name)"
        }
    }
    Write-Host "[oflo-cuda-build] SASS Purity Audit PASSED: 0 tcgen05/TMEM instructions in $($sm120Fatbins.Count) sm120 fatbins"
}
