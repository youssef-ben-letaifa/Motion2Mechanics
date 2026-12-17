[CmdletBinding()]
param(
    [string]$VenvDir = ".venv",
    [string]$OpenSimHome = "C:\OpenSim 4.6"
)

$ErrorActionPreference = "Stop"
$venvPython = Join-Path $VenvDir "Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    Write-Error "Virtual environment not found at $venvPython. Run scripts/setup_env.ps1 first."
}

$opensimBin = Join-Path $OpenSimHome "bin"
if (Test-Path $opensimBin) {
    $env:OPENSIM_HOME = $OpenSimHome
    $env:PATH = "$opensimBin;$env:PATH"
}

Write-Host "=== Motion2Mechanics Doctor ===" -ForegroundColor Cyan
& $venvPython -m motion2mechanics doctor
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
