@echo off
python "%~dp0recording3d\record.py" %*
if errorlevel 1 pause
