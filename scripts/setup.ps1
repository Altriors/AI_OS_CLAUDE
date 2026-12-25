# One-time setup on Windows (PowerShell). NOT executed by the author on Windows: report any failure.
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
if (-not (Get-Command python -ErrorAction SilentlyContinue)) { throw "Python 3.10+ was not found on PATH." }
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe scripts\verify_setup.py
if (Get-Command npm -ErrorAction SilentlyContinue) {
    if (-not (Test-Path "dashboard\dist")) {
        Push-Location dashboard; npm install --no-audit --no-fund; npm run build; Pop-Location
    } else { Write-Host "dashboard\dist already present: skipping the UI build." }
} else { Write-Host "npm not found: the demo API still works; the UI needs dashboard\dist (Node.js 18+ to rebuild)." }
Write-Host "Setup finished. Next: scripts\launch_demo.ps1"
