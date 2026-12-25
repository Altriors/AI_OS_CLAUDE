# Limitations and unresolved verification

## What was and was NOT verified
Executed in a Linux sandbox (Python 3.11.18, CPU torch 2.14.1 for the v1 runs; 2.15.0 for the registry-split verification, PennyLane 0.45.1, Gymnasium 1.4.0):
* the automated test-suite (see the delivery message for the exact counts printed by pytest), including smoke tests of all 16 algorithm x environment combinations;
* `scripts/verify_setup.py`; a real-process Ctrl-C -> `--resume` -> completion cycle; authorization/reserved-seed guards via the CLI.

**Not verified:** Windows execution (PowerShell commands, `gymnasium[box2d]` installation on your machine), GPU use, long training runs,
any claim that any algorithm reaches a given score on any environment within the configured budgets.

## Demo checkpoints (single seed 2000, final checkpoint, 50 eval episodes; NOT results)
| Model | Mean return | Success | Note |
|---|---|---|---|
| DQN, CartPole | 90.4 +- 2.5 | 0% | |
| Double DQN, CartPole | 87.4 +- 14.6 | 0% | reached 500 at step 40k then fell back: unstable training, final checkpoint is poor |
| Rainbow, CartPole | 500 +- 0 | 100% | |
| HQDQN, CartPole | 277.4 +- 127.8 | 20% | very noisy curve (500 at step 45k, 243 at step 50k) |
| DQN, Maze V2 | 0.76 | 100% | optimal return; Maze V2 is deterministic with a fixed start, so std 0 is not a variance estimate |
One seed each: **no ranking may be inferred.** Training times differ (DQN-family ~1 min, Rainbow ~4 min, HQDQN ~15 min on one CPU core).

## Informal developer sanity checks (single seed, tiny budgets; NOT results, NOT part of any report)
Seed 1000, CartPole-v1, default hyper-parameters, greedy evaluation:
| algorithm | steps | eval return at start -> end | note |
|---|---|---|---|
| DQN | 15 000 | 9.7 -> 90 (peaked 186 at step 3 000) | unstable, as vanilla DQN often is |
| Double DQN | 15 000 | 9.7 -> 97 (peaked 263 at step 3 000) | unstable |
| Rainbow | 15 000 | 9.7 -> 498 | |
| HQDQN (4 qubits, 2 layers) | 8 000 | 9.0 -> 218 | |
They only show that the learners move away from random behaviour, i.e. there is no gross implementation error. One seed each: **no ranking may be inferred.**
A tiny Maze V2 run (Double DQN, 6 000 steps) did **not** reach the goal (return -2.0), so whether the configured Maze V2 budget (40 000 steps) suffices is unknown: use the pilot runs.

## Simulator overhead (measured once, 1 CPU core sandbox; your hardware will differ)
Gradient update, batch 64, CartPole: DQN/Double DQN ~1 ms; Rainbow ~3 ms; HQDQN 4q/2L `backprop` ~12 ms; 8q/3L `backprop` ~42 ms; 4q/2L `adjoint` ~1.6 s.
An 8 000-step HQDQN CartPole run took ~153 s vs ~17 s for 15 000 DQN steps. Budget accordingly: the LunarLander and MountainCar budgets (300 k / 200 k steps) will be **many hours** for HQDQN on a laptop CPU.
This is classical simulation of a circuit; it says nothing about quantum hardware, and no quantum speedup is claimed.

## Known limitations / design caveats
* Only four algorithms are active; the 11 planned variants are untested as research and exist as design records.
* PowerShell scripts (`scripts/*.ps1`) and the dashboard's in-browser rendering have not been executed/verified by the author.
* **Maze V2 is my own definition** (the original spec was not provided); see METHODOLOGY.md.
* Hyperparameters are untuned; the YAML budgets/learning rates are starting points. Parameter counts differ between algorithms (confound).
* Rainbow here uses an MLP trunk (not Atari convolutions), PER with batch-max IS normalisation, `gradient_steps=1`.
* Only 1-D Box observations and Discrete actions are supported (sufficient for the four environments).
* Resume is valid but not bit-identical (see REPRODUCIBILITY.md). Checkpoints are loaded with `weights_only=False`: only load files you created.
* `parameter-shift` runs per sample and is extremely slow; `adjoint` is also slow here. `lightning.*` devices are not offered.
* The optional `device: cuda` path exists for classical agents but was not tested.
* Statistics with few seeds are fragile; the tooling flags but cannot fix that.

## Still requires your local verification
1. `python -m pytest` on Windows (expect all tests to pass; report any failure).
2. `pip install` of `gymnasium[box2d]` (LunarLander) on your machine.
3. Pilot runs to confirm budgets/hyper-parameters are sensible before authorizing the formal benchmark.
