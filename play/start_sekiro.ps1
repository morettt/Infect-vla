$ErrorActionPreference = "Stop"
$base = Split-Path (Split-Path (Get-Command conda.exe).Source)
. (Join-Path $base "shell\condabin\conda-hook.ps1")
conda activate infect-vla
if ($env:CONDA_DEFAULT_ENV -ne "infect-vla") { throw "Cannot activate infect-vla" }
& "$env:CONDA_PREFIX\python.exe" -u "$PSScriptRoot\sekiro_live.py" @args
exit $LASTEXITCODE
