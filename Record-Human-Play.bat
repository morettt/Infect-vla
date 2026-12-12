@echo off
node "%~dp0recording2d\record-server.cjs" --open
if errorlevel 1 pause
