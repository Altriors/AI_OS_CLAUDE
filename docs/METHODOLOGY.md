# Methodology

Sections are separated as the project requires: (1) published findings, (2) design choices of this project,
(3) measured results, (4) untested hypotheses.

**Scope.** Exactly four active algorithms (DQN, Double DQN, Rainbow DQN, HQDQN) x four environments = 16 primary combinations (formal: 5 seeds = 80 runs).
Eleven further variants are planned design records only (`PLANNED_VARIANTS.md`): never trained, evaluated or included in any comparison. Shared techniques
(dueling, PER, n-step, Double target) exist only as internal components of Rainbow (Rainbow requires double, dueling, PER, 3-step and C51; its exploration is epsilon-greedy, with NoisyNet-only as a separate ablation) and as non-canonical HQDQN developer settings.
The "improvement transfer" analysis (`analysis/ablation.py`) is dormant until planned variants are enabled.

## 1. Findings from published research (cited from general knowledge; no numbers reproduced)
* DQN (Mnih et al., 2015): replay + target network. Double DQN (van Hasselt et al., 2016): decouple action selection and evaluation.
* Prioritized replay (Schaul et al., 2016), dueling networks (Wang et al., 2016), n-step returns, distributional C51
  (Bellemare et al., 2017), noisy nets (Fortunato et al., 2018) and their combination, Rainbow (Hessel et al., 2018).
* Variational quantum circuits used as function approximators in RL are an active research area; hybrid quantum-classical Q-networks
  have been proposed. No claim of quantum advantage is made or implied here. (Please verify citation details yourself before quoting them in the thesis.)

## 2. Design choices of THIS project (all documented, none tuned)
| Item | Choice |
|---|---|
| Algorithms | `dqn`, `double_dqn`, `hqdqn`, `rainbow` share one trainer, replay/target/optimizer machinery and checkpoint format |
| Canonical flags | DQN: no extras. Double DQN: double target. HQDQN: plain DQN target + hybrid network. Rainbow: double+dueling+PER+n-step(3)+C51, epsilon-greedy exploration (all required; code refuses a partial "Rainbow"). NoisyNet-only Rainbow = non-canonical ablation. Formal runs must be canonical. |
| Network trunk | MLP `[128,128]` for every algorithm (HQDQN replaces the last layer by `->n_qubits -> circuit -> Linear`). Parameter counts differ (Rainbow's noisy/dueling/distributional heads are much larger; HQDQN adds a 4-qubit bottleneck) and are recorded per run: capacity is a confound. |
| Exploration | linear epsilon decay (DQN family, 1.0 -> 0.05); the same schedule for canonical Rainbow (NoisyNet-only Rainbow, epsilon fixed 0, is the ablation). Uniform-random actions until the replay buffer holds `learning_starts` transitions. |
| Target sync | hard copy every `target_update.interval` **gradient updates** (soft/Polyak optional) |
| Termination/truncation | only `terminated` blocks bootstrapping; truncation keeps bootstrapping from the true final observation |
| Budget | identical environment-step budget for all algorithms per environment (`configs/envs/*.yaml`) |
| Hyperparameters | untuned defaults in the YAMLs; per-env learning rates / buffer sizes; Rainbow value support per env. Hyperparameters must be chosen on **pilot** runs (seeds 1000+), never on formal seeds. |
| Seeds | formal seeds `0-4`; per-run seed -> independent named streams (`derive_seed`): model init, agent RNG, train-env resets, periodic-eval, final-eval. Evaluation start states depend only on the run seed, so they are **identical across algorithms** (paired comparison). |
| Checkpoint selection | **primary: final (`last`) checkpoint**. `best` (best periodic eval) is reported separately and is optimistically biased because the same evaluation both selects and scores it (periodic and final evaluations use different seed streams, which limits but does not remove this). |
| Evaluation | periodic: `evaluation.episodes` (default 10) fixed seeds; final: `final_episodes` (default 30) on a separate stream; greedy policy (epsilon 0, noise off). Uses a separate env instance; RNG state is restored afterwards. |

### Environments and success criteria (per episode)
| Env | Criterion | Rationale / caveat |
|---|---|---|
| CartPole-v1 | return >= 475 (limit 500) | Gym "solved" level; a single threshold is a convention, so mean return and length are always reported too |
| LunarLander-v3 | return >= 200 (primary); `landed` = terminated with final reward +100 (secondary) | return>=200 is the Gymnasium reference level; it is not sufficient alone (hovering/long episodes score oddly), so landing rate is logged as well. The `+100/-100` terminal-reward semantics were verified in the installed Gymnasium source. |
| Maze V2 | goal reached | **Maze V2 is this project's own design** (the original external specification was not supplied). 8x8 fixed maze, 4 actions, 8-D observation (position, goal offset, 4 wall sensors), reward -0.01/step, -0.02 extra for bumping, +1 at goal, 200-step truncation. Shortest path 24 steps => optimal return 0.76. If your supervisor's Maze V2 differs, change `envs/maze.py` + `configs/envs/maze_v2.yaml` (the pipeline is unaffected). |
| MountainCar-v0 | flag reached before the 200-step limit | sparse reward: success rate and episode length are the informative metrics; mean return is -200 for failures. Observations are scaled to [-1,1] by the space bounds. |

### Statistics
Per-seed value = mean over that seed's final-evaluation episodes. Across seeds: mean, sample std (ddof=1), 95% **percentile-bootstrap CI of the mean**
(10 000 resamples). Algorithm comparisons use **paired** per-seed differences with a bootstrap CI. Anything with fewer than 5 seeds is flagged
`low_n_warning`: with 5 seeds the intervals are still wide and no superiority claim should rest on a single environment or a single run.
No p-values or "significance" language is produced automatically.

## 3. Measured results
No benchmark results exist. The only measurements are the single-seed demo checkpoints (seed 2000, final checkpoint, 50 evaluation episodes on the exported file),
listed in `PROGRESS_REPORT.md`. They are demonstrations, not evidence for ranking algorithms. Further real numbers appear only in `analysis/*/report.md` generated from your own runs. Real numbers appear only in `analysis/*/report.md` generated by `scripts/analyze.py` from your own runs.

## 4. Untested hypotheses
* Whether the 4-qubit bottleneck/variational layer helps, hurts, or is neutral relative to a same-trunk classical DQN.
* Whether Rainbow's advantages persist on these small tasks with this budget.
* Any statement about sample efficiency, stability or wall-clock efficiency of HQDQN.
