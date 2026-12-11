@echo off
node "%~dp0record-server.cjs" --open
if errorlevel 1 pause
