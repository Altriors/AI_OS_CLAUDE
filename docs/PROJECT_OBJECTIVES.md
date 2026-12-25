# UH-QDQN: authoritative project objectives

This file is the single source of truth for the project's objectives. README, methodology, dashboard text and reports must agree with it.

1. **Unified framework.** Integrate Classical DQN, Double DQN, Rainbow DQN and Hybrid Quantum DQN (HQDQN) into one reinforcement-learning framework (shared trainer, replay, target-network, checkpoint and evaluation machinery).
2. **Hybrid quantum neural network (HQNN).** Use an HQNN in HQDQN for feature representation and *investigate* its contribution to performance. See "What the HQDQN implementation does" below; no improvement is claimed.
3. **Prioritized Experience Replay (PER).** PER improves sample efficiency during training. It is implemented inside Rainbow and stays part of Rainbow. It is **not** a separate algorithm and **not** an additional mandatory experiment. The shared PER component can technically be switched on for the other algorithms as a non-canonical developer setting (`agent.prioritized=true`; `dqn` and `hqdqn` accept it); such runs are never formal runs.
4. **Exploration.** The main formal benchmark uses the agreed **epsilon-greedy Rainbow** (the same linear epsilon schedule as the other algorithms, 1.0 to 0.05) and keeps Rainbow's other components: Double DQN target, dueling heads, PER, 3-step returns, distributional C51. The **original NoisyNet-only Rainbow** is preserved for a separate ablation on all four environments.
5. **Evaluation.** Evaluate the four algorithms on CartPole-v1, LunarLander-v3, Maze V2 and MountainCar-v0, comparing learning speed, sample efficiency, stability, success rate and consistency across seeds.

## The four algorithms (and what is NOT one)
DQN, Double DQN, Rainbow DQN, HQDQN. There is **no standalone Dueling DQN**, no PER-DQN and no PER-HQDQN in this project. Dueling and PER are components of Rainbow. (The design-record entries in `docs/PLANNED_VARIANTS.md` are not part of the thesis scope; they are not implemented as algorithms, trained or evaluated.)

## Experimental structure
| Experiment | Definition | Runs | Where |
|---|---|---|---|
| Main formal benchmark | 4 algorithms x 4 environments x 5 seeds (0-4); Rainbow = epsilon-greedy | 80 | `configs/experiments/formal.yaml` -> `outputs/formal/formal_v1` |
| Ablation: NoisyNet-only Rainbow | original Rainbow configuration, all four environments, seeds 0-4 (paired with the formal seeds; own output tree) | up to 20 | `configs/experiments/ablation_rainbow_noisynet.yaml` -> `outputs/pilot/ablation_rainbow_noisynet_v1` |

The ablation reproduces the original configuration exactly: its config hash equals the hash of the historical Rainbow runs (tested in `tests/test_rainbow_exploration.py`). Nothing in this table has been run by the patch; counts of completed runs come from `outputs/`, never from this document.

## Result provenance (historical results are preserved, not relabelled)
* `outputs/pilot/pilot_v1` (20,000 steps, seeds 1000/1001): its Rainbow runs used the **NoisyNet-only** configuration.
* Any Rainbow run already present under `outputs/formal/formal_v1` was produced with the **NoisyNet-only** configuration (for example Maze V2 seeds 0-4: 1 of 5 seeds reached the goal during training). It is a historical result, not a run of the canonical epsilon-greedy Rainbow. The runner refuses to skip or overwrite such a directory (`[CONFIG MISMATCH]`); `scripts/archive_noisynet_rainbow.ps1` moves it to `outputs/historical/` without modifying its contents, and the formal Rainbow runs are then produced fresh.
* DQN, Double DQN and HQDQN results are unaffected: their configuration hashes did not change.

## What the HQDQN implementation does (for objective 2)
Observation -> classical MLP trunk -> `n_qubits` rotation angles (`pi*tanh`) -> angle embedding (RY) -> trainable variational layers (rotations + CNOT ring) -> Pauli-Z expectation values on all qubits -> classical linear decoder -> Q-values. The circuit is simulated classically (PennyLane `default.qubit`): no quantum hardware and no speed-up claim. In the CartPole configuration only 24 of 17,702 parameters are quantum (0.14%). A control that isolates the circuit's contribution from the classical bottleneck (`classical_bottleneck_dqn`) exists only as a planned design record, so the formal benchmark can show whether HQDQN performs differently, but not by itself why. Any statement that the HQNN "enhances" representation is a hypothesis to be tested by the results, not a finding.

## PER details that must not regress
Rainbow's optimisation loss is the importance-weighted **cross-entropy** between the projected target distribution and the predicted distribution. The **PER priorities** are the per-sample **KL divergence** KL(target || predicted) (clamped at 0), computed separately under `torch.no_grad()`; the logged metric is `priority_kl`. `tests/test_rainbow_priorities.py` recomputes both independently and fails if the priorities become the cross-entropy again.
