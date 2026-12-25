# Apply the corrected patch (replaces the earlier uhqdqn_objectives_rainbow_patch.zip; do NOT use that one)

This patch never overwrites your existing Python, test, config or doc files wholesale. Existing files are changed by guarded hunks that must match YOUR copy;
anything that does not match is reported and left alone. Your KL-priority Rainbow (src\uhqdqn\agents\rainbow.py, training.py, metrics.py) is preserved.

    cd D:\PROJECTS\ps\uhqdqn_project_claude
    Copy-Item dashboard ..\dashboard_backup -Recurse
    Remove-Item dashboard\dist\assets\*
    Expand-Archive -Force $HOME\Downloads\uhqdqn_objectives_rainbow_patch_v2.zip .
    python apply_objectives_patch.py --check          # report only. Expect: "24 file(s) to change, 0 problem(s)"
    python apply_objectives_patch.py --apply          # writes; originals go to patch_backup\

If --check lists CONFLICT lines, send me those lines (your copy differs from what the patch expects); use --apply --skip-failed only to apply the matching files.

    python -m pytest -q
    python scripts\formal_readiness.py
    python scripts\run_experiments.py --spec configs\experiments\formal.yaml --dry-run                                  # 80 runs
    python scripts\run_experiments.py --spec configs\experiments\ablation_rainbow_noisynet.yaml --dry-run              # 20 runs, seeds 0-4
    python scripts\run_experiments.py --spec configs\experiments\formal.yaml --authorize-formal --envs maze_v2 --algos rainbow --dry-run   # shows [CONFIG MISMATCH] for old NoisyNet runs

Archive the old NoisyNet Maze V2 Rainbow runs (moves folders, deletes nothing):
    .\scripts\archive_noisynet_rainbow.ps1            # dry run
    .\scripts\archive_noisynet_rainbow.ps1 -Apply

Nothing here starts training, edits formal.yaml / pilot.yaml, or touches existing results.
