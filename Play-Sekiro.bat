@echo off
setlocal
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0play\start_sekiro.ps1" %*
if errorlevel 1 (pause & exit /b 1)
