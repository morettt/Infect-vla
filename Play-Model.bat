@echo off
cd /d "%~dp0"
if "%~1"=="" (
    python model_play_dt600.py
) else (
    python model_play_dt600.py %*
)
if errorlevel 1 pause
