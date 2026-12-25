# Run the test suite in chunks (default excludes tests marked `planned`). Add -Planned to run only the planned-variant component tests.
param([switch]$Planned)
$ErrorActionPreference = "Continue"
Set-Location (Join-Path $PSScriptRoot "..")
$py = ".\.venv\Scripts\python.exe"
if ($Planned) { & $py -m pytest -m planned --tb=short; exit $LASTEXITCODE }
$chunks = @(
  @("tests\test_config.py","tests\test_models.py","tests\test_replay.py","tests\test_targets_and_agents.py","tests\test_rainbow_agent.py","tests\test_rainbow_audit.py","tests\test_registry_four.py"),
  @("tests\test_hybrid_variants.py","tests\test_quantum_interfaces.py","tests\test_ablation_analysis.py"),
  @("tests\test_envs.py","tests\test_env_modularity.py","tests\test_pipeline.py","tests\test_regression.py","tests\test_trainer_hooks.py"),
  @("tests\test_demo_backend.py"),
  @("tests\test_windows_io.py"),
  @("tests\test_monitor.py"),
  @("tests\test_analysis_formal.py"),
  @("tests\test_pilot_diagnostics.py"),
  @("tests\test_quantum_inspector.py"),
  @("tests\test_smoke.py"))
$fail = 0
foreach ($c in $chunks) { & $py -m pytest --tb=short @c; if ($LASTEXITCODE -ne 0) { $fail = 1 } }
exit $fail
