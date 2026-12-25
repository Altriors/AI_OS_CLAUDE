> **Historical-results note:** Rainbow numbers in this document were produced with the original **NoisyNet-only** Rainbow configuration (before the canonical Rainbow became epsilon-greedy). They are preserved as written and must be labelled "Rainbow (NoisyNet-only)". See `docs/PROJECT_OBJECTIVES.md`.

# Persistent progress report

Legend: DONE+TESTED, DONE (not fully tested), PARTIAL, TODO, UNVERIFIED.

## Test results (Linux sandbox, Python 3.11, torch 2.15.0, PennyLane 0.45.1, Gymnasium 1.4.0; after the registry split)
| Chunk | Result |
|---|---|
| config, models, replay, targets/agents, Rainbow agent + audit | 105 passed |
| hybrid variants (active only), quantum interfaces, ablation analysis | 46 passed (29 `planned` deselected) |
| envs, env modularity, pipeline, regression, trainer hooks | 60 passed |
| demo backend (API contract vs `types.ts`, sessions, recording, training schema) | 18 passed |
| `test_registry_four.py` + smoke (4 algorithms x 4 environments) | 34 passed (18 + 16) |
| **Default suite total** | **263 passed, 0 failed, 0 skipped** |
| `-m planned` (planned-variant component tests, developer switch on) | 29 passed |
| `python scripts/demo.py --selftest` | 10/10 (6 pretrained models visible) |
Run in chunks, not as a single pytest invocation. Smoke tests are not evidence that any algorithm learns.

## Items
| Item | Status |
|---|---|
| Four-algorithm framework; Rainbow with all six components | DONE+TESTED |
| HQDQN circuit, gradients, circuit description, shots/probabilities | DONE+TESTED |
| Registry split 4 active / 11 planned (variants, config, scripts, API, training manager, selftest, dashboard registry/types, tests) | DONE+TESTED |
| Dashboard 4-algorithm cut, `npm run build` | DONE (build verified; browser rendering NOT verified) |
| Demo models | 6/6 registered (below) |
| Docs: QUANTUM_ARCHITECTURE, API_REFERENCE, EXAMINER_DEMO_GUIDE, EXTENDING_ENVIRONMENTS, METHODOLOGY/LIMITATIONS/README updates | DONE (examiner timings not rehearsed) |
| Windows PowerShell scripts (`setup.ps1`, `launch_demo.ps1`, `run_tests.ps1`) | WRITTEN, NOT EXECUTED on Windows |
| Primary 16-combination experiments | NOT RUN (formal 80-run benchmark needs explicit authorization; seeds 0-4 reserved) |
| GitHub `Altriors/HQDQN` | PARKED |

## Demo checkpoints (seed 2000, final checkpoint, 50 eval episodes on the exported file; single attempt each; NOT results)
| Model | Steps | Mean return | Success | Train time | Note |
|---|---|---|---|---|---|
| DQN, CartPole | 50k | 90.4 +- 2.5 | 0% | | |
| Double DQN, CartPole | 50k | 87.4 +- 14.6 | 0% | 70 s | peaked 500 at step 40k, final checkpoint poor |
| Rainbow, CartPole | 50k | 500 +- 0 | 100% | 259 s | |
| HQDQN, CartPole | 50k | 277.4 +- 127.8 | 20% | 907 s | very noisy curve (500 at 45k, 243 at 50k) |
| DQN, Maze V2 | 40k | 0.76 | 100% | 60 s | optimal return; deterministic env, std 0 is not a variance estimate |
| HQDQN, Maze V2 | 40k | 0.76 | 100% | 734 s | first process was killed by a sandbox recycle at ~step 8000 (never registered); rerun from scratch with the same seed |
No ranking or superiority claim may be drawn from one seed per cell.

## Defects found and fixed this session
Stale 15-algorithm assertions; tests building planned variants; wrong double-target assertion for HQDQN in a hook test; stale imports of removed recording helpers;
`list(imageio reader)` MemoryError (test bug: unbounded reader length); flaky fixed-sleep timing test (now event-driven, 3/3).

## Known risks
* Torch 2.15.0 here vs 2.14.1 in `requirements-lock.txt`.
* Windows execution, GPU, browser rendering untested. Hyperparameters untuned; DQN-family CartPole training is unstable.
* Handover assumed the zip was under `outputs/`; it was under `uploads/`.


## Update: live dashboard integration and formal-benchmark preparation
| Item | Status |
|---|---|
| Read-only experiment monitor (`src/uhqdqn/demo/monitor.py`, `/api/monitor/*`, SSE) | DONE+TESTED (17 tests, real training processes incl. SIGKILL/STOP/resume) |
| Live Monitor + Benchmark pages (`dashboard/src/features/Monitor.tsx`, `Benchmark.tsx`, `api/monitor.ts`) | DONE; `tsc` + build pass; rendered in jsdom against the real server incl. live following of a real run. **Not verified in a real browser** |
| 80-run formal matrix, readiness audit (`scripts/formal_readiness.py`, `analysis/formal_readiness/`) | DONE (13/13 checks); formal.yaml unchanged |
| Final analysis pipeline (`scripts/analyze_formal.py`, `analysis/formal.py`) | DONE+TESTED (8 tests) |
| Pilot results integration (32 runs) | **UNVERIFIED: `pilot_results.zip` was not available.** The loader reads the real on-disk layout and is tested on real tiny runs, not on your archive |
| MountainCar / HQDQN investigation | PARTIAL: configuration/code/measurement findings only (docs/MOUNTAINCAR_HQDQN_INVESTIGATION.md); data-dependent questions open |
| Existing suite after the change | 263 passed (unchanged), 0 failed; new tests: 25 passed |
| Formal benchmark | NOT STARTED (awaits your authorization); no formal outputs exist |


## Update: Quantum Inspector, Windows fixes and real pilot data
| Item | Status |
|---|---|
| Quantum Inspector HTTP 400 (`POST /api/inspect/forward`) | FIXED: the page sent a 4-value CartPole default to the 8-input Maze V2 model and discarded the backend's explanation; it now reads the model's environment, pre-fills a real observation, blocks wrong lengths and shows the backend message |
| Environment-specific Inspector (labels, units, drawings, six separate stages, actual dimensions) | DONE; 6 jsdom page tests (4 environments, real checkpoints) + 33 backend tests (8 on the real pilot HQDQN checkpoints) pass |
| `WinError 10053` / `ConnectionAbortedError` noise | FIXED (whole `ConnectionError` family handled; real errors still printed); 3 tracebacks -> 0 in a reproduction |
| 3 failing Windows tests (`cp`, `SIGKILL`) | REWRITTEN portably; pass on Linux (py3.11 and py3.12); **not re-run on Windows** |
| 32 real pilot runs | present, unique, complete, 32/32 hash-verified; shown by Live Monitor and Benchmark (numbers equal the files) |
| Pilot analysis (`scripts/pilot_diagnostics.py`, `analysis/pilot_v1/`, `docs/MOUNTAINCAR_HQDQN_INVESTIGATION.md`) | DONE: measured findings separated from untested hypotheses; formal workload extrapolated from pilot timings (34.2-47.5 h) |
| Python 3.12 | new tests pass (44 with the real pilot data present) |
| Formal benchmark | NOT STARTED; `formal.yaml` and seeds 0-4 untouched |
| Not verified | real browser; rewritten hard-kill test on Windows |

## Update: Windows file-sharing failure (WinError 5 on progress.json)
Found by the Windows regression run: the monitor's reads blocked the trainer's `os.replace` and killed the training run. FIXED in two layers (shared-mode reads; bounded retries on replace/unlink, including `.run.lock` and the CSV rewrite on resume) with `tests/test_windows_io.py` (20 tests; all fault-injection, emulation, guard and stress tests pass on Linux). **Not verified on Windows by me**: the sharing semantics can only be confirmed by running `tests\test_windows_io.py` and `tests\test_monitor.py` there.
