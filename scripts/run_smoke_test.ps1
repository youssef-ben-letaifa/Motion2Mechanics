[CmdletBinding()]
param(
    [string]$VenvDir = ".venv",
    [string]$OpenSimHome = "C:\OpenSim 4.6"
)

$ErrorActionPreference = "Stop"
$venvPython = Join-Path $VenvDir "Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    Write-Error "Virtual environment not found at $venvPython."
}

$opensimBin = Join-Path $OpenSimHome "bin"
if (Test-Path $opensimBin) {
    $env:OPENSIM_HOME = $OpenSimHome
    $env:PATH = "$opensimBin;$env:PATH"
}

Write-Host "Running OpenSim 4.6 Python API + CLI smoke test..." -ForegroundColor Cyan
$smokeCode = @'
import os, pathlib, subprocess, tempfile
import opensim as osim
import numpy as np

print("numpy:", np.__version__)
print("opensim:", osim.GetVersionAndDate())

osim_home = pathlib.Path(os.environ.get("OPENSIM_HOME", r"C:\OpenSim 4.6"))
geom = osim_home / "Geometry"
if geom.exists():
    osim.ModelVisualizer.addDirToGeometrySearchPaths(str(geom))

model_path = osim_home / "sdk" / "Python" / "opensim" / "tests" / "gait10dof18musc_subject01.osim"
model = osim.Model(str(model_path))
model.initSystem()
print("Loaded model:", model.getName(), "bodies:", model.getNumBodies(), "coords:", model.getNumCoordinates())

opensim_cmd = osim_home / "bin" / "opensim-cmd.exe"
if opensim_cmd.exists():
    with tempfile.TemporaryDirectory(prefix="m2m_smoke_") as tmp:
        res = subprocess.run([str(opensim_cmd), "--version"], cwd=tmp, capture_output=True, text=True, check=True)
        print("opensim-cmd:", res.stdout.strip().splitlines()[0])
print("SMOKE_TEST_PASSED")
'@

$smokeCode | & $venvPython -
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
