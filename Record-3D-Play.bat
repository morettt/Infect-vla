@echo off
setlocal
call conda activate infect-vla || (pause & exit /b 1)
"%CONDA_PREFIX%\python.exe" "%~dp0recording3d\record.py" %*
if errorlevel 1 pause
