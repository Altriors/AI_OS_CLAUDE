# HANDOVER: UH-QDQN (Unified Hybrid Quantum Deep Q-Network) — read this first in a new session

## 1. Scope (fixed by the user; do not change)
* **Four active algorithms:** DQN, Double DQN, Rainbow DQN, HQDQN (our proposed hybrid quantum-classical algorithm).
* **Four environments:** CartPole-v1, LunarLander-v3, Maze V2, MountainCar-v0 → **16 primary combinations** (formal spec = 5 seeds = 80 runs).
* **Eleven further entries are RETAINED as planned design records** (see `docs/PLANNED_VARIANTS.md`): not implemented as algorithms, not trained,
  not evaluated, never in the primary comparison, API, dashboard or CLI. Rainbow (formal) = double + dueling + PER + 3-step + C51 with EPSILON-GREEDY exploration; the original NoisyNet-only Rainbow is a separate ablation (see docs/PROJECT_OBJECTIVES.md).
* Never fabricate results. **No formal benchmark (80 runs) without the user's explicit authorization.** Reserved formal seeds: 0-4.
* Maze V2 is OUR OWN 8x8 design (original maze spec not supplied). "Beacon Reach" spec is missing: not implemented (clear error message).
* No quantum-hardware or speed-up claims: the circuit is a classical PennyLane `default.qubit` simulation.

## 2. State at hand-over (verify before relying on it)
Registry split, scripts, API, dashboard (4 algorithms), tests (`planned` marker, `test_registry_four.py`) and docs are DONE. Default suite 263 passed (run in chunks),
29 planned-marked passed, selftest 10/10. All 6 demo models are registered (see docs/PROGRESS_REPORT.md for the measured scores, including failures).
NOT done / unverified: primary 16-combination experiments (no results exist), formal benchmark (needs explicit authorization), PowerShell scripts on Windows,
browser rendering of the dashboard, GitHub (parked).

## 3. TODO
1. Rebuild the environment (section 4) and re-run the chunked suite (`scripts/run_tests.ps1` lists the chunks).
2. Rehearse `docs/EXAMINER_DEMO_GUIDE.md` in a browser; fix UI problems found.
3. Pilot runs (seeds 1000+), then ONLY with explicit authorization the formal benchmark.

## 4. Rebuild the sandbox (it gets recycled; only /mnt/user-data survives)
```
mkdir -p /home/claude/mm /home/claude/work && cd /home/claude/mm
curl -sL https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64 -o micromamba && chmod +x micromamba
export MAMBA_ROOT_PREFIX=/home/claude/mm/root
./micromamba create -y -q -n qdqn -c conda-forge --override-channels python=3.11 pytorch-cpu numpy pyyaml matplotlib pytest
PY=/home/claude/mm/root/envs/qdqn/bin/python; $PY -m pip install -q pennylane gymnasium "gymnasium[box2d]" imageio imageio-ffmpeg
cd /home/claude/work && unzip -q /mnt/user-data/outputs/uhqdqn_project_handover.zip      # then: cd uhqdqn_project
cd dashboard && npm install --no-audit --no-fund && npm run build                        # node/npm exist in the sandbox
```
(PyPI's default torch pulls GBs of CUDA libs and fills the disk: use the conda-forge `pytorch-cpu` as above.) Verified versions: torch 2.14.1, PennyLane 0.45.1, Gymnasium 1.4.0, NumPy 2.4.6, Python 3.11.

## 5. Sandbox lessons (cost me hours)
* **Never `pkill -f <pattern>` / `pgrep -f <pattern>` when the pattern appears in your own command line**: it kills/matches your own shell.
* Plain `nohup ... &` dies between tool calls. Use `(setsid nohup cmd > log 2>&1 < /dev/null &)`. Even then the sandbox may be recycled: **save to /mnt/user-data/outputs often** (`work/ckpt.sh`).
* Memory is ~3-4 GB / 1 core: do not run heavy tests while training; run pytest in chunks (`--tb=short`, `timeout 280`).
* Background `pytest` runs silently died at ~80%: prefer foreground chunks. Test chunks that passed pre-split: core/models/hybrid/rainbow/ablation 178; env/pipeline/regression/hooks 60; smoke 16.
* The dashboard API contract is the user's `dashboard/docs/API_CONTRACT.md` + `dashboard/src/api/types.ts` (source of truth); `tests/test_demo_backend.py` parses `types.ts` to check responses.

## 6. Commands
```
python -m pytest -q -p no:cacheprovider --tb=short tests/test_config.py            # chunk by file
python scripts/demo.py --selftest                                                    # end-to-end workflow check (needs dashboard/dist or backend-only)
python scripts/demo.py                                                               # dashboard at http://127.0.0.1:8000
python scripts/make_demo_models.py --algo rainbow --env cartpole --seed 2000         # all 6 demo models are already registered; a new attempt needs a new seed (earlier attempts are never replaced)
python scripts/run_experiments.py --spec configs/experiments/pilot.yaml --dry-run    # 4 algos x 4 envs x seeds
python scripts/run_experiments.py --spec configs/experiments/formal.yaml --authorize-formal   # ONLY with explicit user authorization
```
Measured cost (1-core sandbox): HQDQN update ~12 ms (4q/2L, backprop) vs DQN ~1 ms; `adjoint` ~1.6 s (impractical); HQDQN runs are ~10-20x slower than DQN.

## 7. Key facts / decisions
* Config hashes of the 16 original combinations are stable (`tests/frozen_config_hashes_v1.json`), so v1 runs resume/verify. New config fields are omitted from the hash at default values.
* Checkpoints: `last.pt` full (resume), `best.pt` model-only (biased), `latest_model.pt` snapshot. Demo export = FINAL checkpoint only, evaluated on the exported file with seed stream `demo_export_eval`; every attempt stays registered (`attempts`), never silently replaced.
* Resume is valid but not bit-identical. Ctrl-C/STOP file → graceful checkpoint. Pause = graceful stop; Resume = new process with `--resume`.
* Provenance badges: PRETRAINED / SAVED EXPERIMENT / LIVE TRAINING / UNTRAINED (models), `source` live|recorded (data). Untrained models are always labelled; the UI mock mode is synthetic and must be labelled so.
* HQDQN internal options (dueling, re-uploading, separate circuits, frozen circuit) stay as dev-only non-canonical settings; the primary HQDQN is the baseline (4 qubits, 2 layers, RY encoding, strongly-entangling, backprop). Formal runs must be canonical.
* Rainbow has ~7x DQN's parameters (122,674 vs 17,410 on CartPole); report parameter counts (`scripts/param_counts.py`).
