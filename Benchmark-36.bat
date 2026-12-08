@echo off
cd /d "%~dp0"
if "%~1"=="" (
    python benchmark\eval_dt600.py "models\ema_6.pt"
) else (
    python benchmark\eval_dt600.py %*
)
if errorlevel 1 pause
