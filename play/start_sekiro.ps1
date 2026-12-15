$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$env:PYTHONIOENCODING = "utf-8"
$base = Split-Path (Split-Path (Get-Command conda.exe).Source)
. (Join-Path $base "shell\condabin\conda-hook.ps1")
conda activate infect-vla
if ($env:CONDA_DEFAULT_ENV -ne "infect-vla") { throw "Cannot activate infect-vla" }
Write-Host "[2/4] Python: $env:CONDA_PREFIX - loading PyTorch and WGC..."
& "$env:CONDA_PREFIX\python.exe" -u "$PSScriptRoot\sekiro_live.py" @args
exit $LASTEXITCODE
