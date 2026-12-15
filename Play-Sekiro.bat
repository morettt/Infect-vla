@echo off
setlocal
cd /d "%~dp0"
title Sekiro AI - Tab+O / F10
echo [1/4] Starting Sekiro AI - activating infect-vla...
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0play\start_sekiro.ps1" %*
if errorlevel 1 (pause & exit /b 1)
