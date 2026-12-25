<#
.SYNOPSIS
  Moves existing Rainbow runs under outputs\formal that were produced with the ORIGINAL NoisyNet-only configuration
  to outputs\historical\noisynet_rainbow_formal_v1, so the canonical epsilon-greedy Rainbow can be run in their place.
.DESCRIPTION
  DRY RUN by default: prints what would move. Pass -Apply to move. Nothing is deleted, copied or edited: run folders are moved intact.
  A run is moved only if its run_manifest.json records noisy-net Rainbow (config.yaml says "noisy: true").
#>
param([switch]$Apply, [string]$Root = "outputs\formal\formal_v1", [string]$Dest = "outputs\historical\noisynet_rainbow_formal_v1")
Get-ChildItem -Path $Root -Recurse -Directory -Filter "seed_*" -ErrorAction SilentlyContinue |
  Where-Object { $_.Parent.Name -eq "rainbow" -and (Test-Path "$($_.FullName)\config.yaml") -and (Select-String -Path "$($_.FullName)\config.yaml" -Pattern "^\s*noisy:\s*true" -Quiet) } |
  ForEach-Object {
    $rel = $_.FullName.Substring((Resolve-Path $Root).Path.Length).TrimStart('\')
    $target = Join-Path $Dest $rel
    if ($Apply) { New-Item -ItemType Directory -Force -Path (Split-Path $target) | Out-Null; Move-Item -LiteralPath $_.FullName -Destination $target; "MOVED  $rel" }
    else { "WOULD MOVE  $rel  ->  $target" }
  }
if ($Apply) { Set-Content -Path (Join-Path $Dest "LABEL.txt") -Value "Historical results: Rainbow with NoisyNet-only exploration (original configuration), formal seeds. Not canonical epsilon-greedy Rainbow. Contents unmodified." -ErrorAction SilentlyContinue }
