@echo off
cd /d "%~dp0"
python -X utf8 benchmark\eval_dt600.py %*
if errorlevel 1 pause
