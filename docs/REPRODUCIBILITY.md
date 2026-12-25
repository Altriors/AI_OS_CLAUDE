# Reproducibility and experiment management

## What is recorded per run (`outputs/<kind>/<name>/<env>/<algo>/seed_<n>/`)
`config.yaml` (fully resolved), `episodes.csv` (return, length, success, landed, epsilon, wall time), `train_log.csv`
(loss, mean Q, |TD|, grad-norm, epsilon, beta, buffer size, steps/s), `eval.csv` (periodic evaluation), `final_eval.json`
(last **and** best checkpoint; per-episode returns/lengths/success and seeds), `checkpoints/last.pt` (resumable), `checkpoints/best.pt` (model only),
`run.log`, and `run_manifest.json` (algorithm, env, seed, kind, config hash, canonical flag, budget, env steps, gradient updates, episode count,
parameter count, runtime split train/eval/io, resume history, Python/torch/PennyLane/Gymnasium/NumPy/PyYAML versions + platform, SHA-256 + size of every result file, status).

## Integrity mechanisms
* All JSON/manifest/checkpoint writes are atomic (temp file + `os.replace`).
* One run = one directory = one lock file (`.run.lock`, `O_EXCL`). There is **no shared mutable experiment manifest**, so parallel processes working on different runs cannot corrupt each other;
  the experiment-level view is derived by scanning run manifests.
* A run is aggregated only if its manifest says `completed`, no lock is present, and every recorded file hash still matches. Interrupted/failed/locked/tampered runs are excluded and listed.
* CSV rows are flushed per row; the reader drops a trailing partial line.
* A hard crash (power loss, `kill -9`) can leave a stale lock: re-run with `--break-lock --resume` once you are sure nothing else uses the directory.

## Resume vs evaluate
* **Resume** (`train.py ... --resume`): loads `last.pt` (weights, target net, optimizer, counters, agent RNG, global RNG streams, trainer state, replay buffer). Config hash must match exactly.
  Ctrl-C finishes the current step, writes a checkpoint, marks the run `interrupted`. CSVs are truncated to the checkpoint step so nothing is duplicated; an evaluation that was due exactly at the checkpoint step is run on resume.
  The in-flight episode and unfinished n-step windows are discarded (the episode restarts with its deterministic reset seed), so a resumed run is *valid but not bit-identical* to an uninterrupted one.
  If `train.save_replay_in_checkpoint=false`, the buffer is lost and warm-up repeats (uniform-random actions, no learning) until `learning_starts` is re-reached; this is flagged `resumed_without_replay` in the manifest.
* **Evaluate** (`evaluate.py --checkpoint ...`): loads model weights only, never changes any run directory unless you pass `--out`.

## Determinism
`seed_everything` + named seed streams (`derive_seed`). Two runs with the same config/seed produce identical logs and weights on the same machine/software stack (tested on CPU; wall-clock columns excepted).
Cross-platform bit-identity is not promised (BLAS/PennyLane versions).

## Pilot vs formal separation
Different directories, different seeds (formal `0-4` are reserved and rejected for dev/pilot), formal requires `--authorize-formal`; `run_experiments.py --dry-run` lists runs without executing anything.
