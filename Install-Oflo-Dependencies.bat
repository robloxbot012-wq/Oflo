@echo off
setlocal
title Oflo - Install Dependencies
echo ============================================================
echo   Offload (Oflo) - Dependency Bootstrapper
echo ============================================================
echo.
set "ROOT=%~dp0"
if exist "%ROOT%scripts\install-dependencies.ps1" (
    powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%scripts\install-dependencies.ps1" -RegisterStartup %*
) else if exist "%ROOT%install-dependencies.ps1" (
    powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%install-dependencies.ps1" -RegisterStartup %*
) else (
    echo ERROR: install-dependencies.ps1 not found next to this launcher.
    pause
    exit /b 1
)
echo.
echo Finished. Press any key to close...
pause >nul
