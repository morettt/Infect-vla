@echo off
cd /d "%~dp0"
python -X utf8 model_play_dt600.py %*
if errorlevel 1 pause
