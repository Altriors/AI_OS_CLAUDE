# Start the demo backend + dashboard at http://127.0.0.1:8000 (localhost only). Add -SelfTest to run the end-to-end check instead.
param([switch]$SelfTest)
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
$py = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "Run scripts\setup.ps1 first." }
if ($SelfTest) { & $py scripts\demo.py --selftest } else { & $py scripts\demo.py }
