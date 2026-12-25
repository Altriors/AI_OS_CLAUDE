# Unified Hybrid Quantum Deep Q-Network Framework (UH-QDQN)

One shared RL framework that trains and compares exactly **four algorithms**: **DQN, Double DQN, Rainbow DQN and HQDQN** (the proposed hybrid
quantum-classical DQN) on exactly **four environments**: `CartPole-v1`, `LunarLander-v3`, `Maze V2`, `MountainCar-v0`
(= **16 primary combinations**; the formal specification is 5 seeds = 80 runs).

Project objectives (authoritative): [`docs/PROJECT_OBJECTIVES.md`](docs/PROJECT_OBJECTIVES.md). Rainbow in the formal benchmark explores **epsilon-greedy** and keeps double, dueling, PER, 3-step and C51;
the original NoisyNet-only Rainbow is a separate ablation (`configs/experiments/ablation_rainbow_noisynet.yaml`). Dueling and PER are Rainbow components, not separate algorithms.

Eleven further variants (dueling / PER / n-step / combined DQN and HQDQN, classical-bottleneck and frozen-circuit controls) are kept **only as planned
design records** (`docs/PLANNED_VARIANTS.md`, `configs/planned/`). They are not implemented as algorithms, trained or evaluated, and are rejected by the CLI, API and dashboard.

**Status honesty.** The framework, tests, demo and analysis tooling exist. **No benchmark has been run**: there are no research results in this repository
(the formal 80-run benchmark requires explicit authorization; seeds 0-4 are reserved). The few demo checkpoints in `demo_models/` are single-seed demonstrations
whose measured scores are listed in `docs/PROGRESS_REPORT.md`, including failures; they support no ranking of algorithms.
The HQDQN circuit is a **classical simulation** (PennyLane `default.qubit`): no quantum hardware and no speed-up claim.
Maze V2 is this project's own 8x8 design (the original spec was not supplied); "Beacon Reach" is not implemented.

## Layout
```
configs/        base.yaml, envs/*.yaml, algos/*.yaml (4 active), experiments/{pilot,formal}.yaml, planned/ (11 design records)   (layered YAML; unknown keys are errors)
src/uhqdqn/     config, variants, seeding, envs/, replay/, models/, agents/, training, evaluation, checkpoint, io_utils, metrics, analysis/, demo/ (backend + API)
dashboard/      React/Vite/TypeScript UI (dist/ prebuilt)
demo_models/    registered demo checkpoints + provenance
scripts/        train.py  run_experiments.py  evaluate.py  analyze.py  verify_setup.py  demo.py  make_demo_models.py  param_counts.py  *.ps1 (Windows)
tests/          unit / integration / regression / smoke (pytest; no test trains for long)
docs/           METHODOLOGY  ALGORITHMS  QUANTUM_ARCHITECTURE  API_REFERENCE  EXAMINER_DEMO_GUIDE  EXTENDING_ENVIRONMENTS  PLANNED_VARIANTS  REPRODUCIBILITY  LIMITATIONS  PROGRESS_REPORT
```
All scripts add `src/` to the path themselves; nothing needs `pip install -e`.

## Quick start
Windows (PowerShell):
```
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1   # venv + requirements + verify_setup (+ UI build if Node.js exists)
powershell -File scripts\run_tests.ps1                      # tests in chunks (planned-variant tests excluded)
powershell -File scripts\launch_demo.ps1                    # dashboard at http://127.0.0.1:8000  (add -SelfTest for the end-to-end check)
python scripts\train.py --algo dqn --env cartpole --seed 1000
```
Linux/macOS: `pip install -r requirements.txt`, `python -m pytest`, `python scripts/demo.py`.
The PowerShell scripts were written but **not executed on Windows** by the author; report any failure.

## Live monitor and benchmark dashboard
`python scripts/demo.py` then open `#/monitor` (live training metrics and charts of runs started with the normal CLI) and `#/benchmark` (80-run formal matrix, pilot/formal
results, algorithm and environment comparison). Read-only observer; see `docs/LIVE_MONITOR.md`. Formal readiness: `python scripts/formal_readiness.py` and
`docs/FORMAL_BENCHMARK_READINESS.md`. Final analysis: `python scripts/analyze_formal.py --root outputs/formal/formal_v1 --out analysis/formal_v1 --expect-runs 80`.

## Selecting experiments without editing code
`--algo {dqn,double_dqn,hqdqn,rainbow}`, `--env {cartpole,lunarlander,maze_v2,mountaincar}`, `--seed N`, `--total-steps N`,
`--set section.key=value` (repeatable, e.g. `--set quantum.n_qubits=6`). Every value is validated and flows into the component that uses it.

## Run kinds and safety rails
| kind | output tree | seeds | authorization |
|---|---|---|---|
| `dev` (default for train.py) | `outputs/dev/...` | any **except** reserved formal seeds | none |
| `pilot` | `outputs/pilot/pilot_v1/...` | `1000, 1001` (disjoint from formal) | none |
| `formal` | `outputs/formal/formal_v1/...` | `0-4` (reserved) | **`--authorize-formal` required** |

Existing runs are never overwritten unless `--overwrite` is given; interrupted runs continue only with `--resume`.
