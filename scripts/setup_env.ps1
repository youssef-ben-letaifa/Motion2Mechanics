[CmdletBinding()]
param(
    [string]$PythonExe = "python",
    [string]$VenvDir = ".venv"
)

$ErrorActionPreference = "Stop"

Write-Host "Motion2Mechanics No-Conda Environment Setup" -ForegroundColor Cyan

# Ensure Conda is not required or invoked
$pyVersion = & $PythonExe --version 2>&1
Write-Host "Using host Python: $pyVersion"

if (-not (Test-Path $VenvDir)) {
    Write-Host "Creating virtual environment at $VenvDir..."
    & $PythonExe -m venv $VenvDir
    if ($LASTEXITCODE -ne 0) { throw "Failed to create venv at $VenvDir" }
}

$venvPython = Join-Path $VenvDir "Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    throw "Virtual environment Python not found at $venvPython"
}

Write-Host "Upgrading pip inside $VenvDir..."
& $venvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "Failed to upgrade pip" }

Write-Host "Installing OpenSim 4.6 and NumPy >= 2.1..."
& $venvPython -m pip install "numpy>=2.1,<3.0" "opensim==4.6"
if ($LASTEXITCODE -ne 0) { throw "Failed to install opensim==4.6" }

Write-Host "Installing Motion2Mechanics package and dev dependencies..."
& $venvPython -m pip install -e ".[dev]"
if ($LASTEXITCODE -ne 0) { throw "Failed to install motion2mechanics" }

Write-Host "Environment setup complete." -ForegroundColor Green
