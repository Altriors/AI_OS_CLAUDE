> **Scope note (see `docs/PROJECT_OBJECTIVES.md`):** these are design records only. There is no standalone Dueling DQN, PER-DQN or PER-HQDQN in the project; Dueling and PER are components of Rainbow. Nothing below is implemented as an algorithm, trained or evaluated.

# Planned variants (retained in the design; NOT implemented as algorithms, trained or evaluated)

The project has exactly **four active algorithms**: DQN, Double DQN, Rainbow DQN and HQDQN, evaluated on **four environments**
(CartPole-v1, LunarLander-v3, Maze V2, MountainCar-v0): **16 primary combinations**.

The eleven entries below are kept as project-design records (registry data in `src/uhqdqn/variants.py` with `status="planned"`,
configuration in `configs/planned/algos/`, ablation specs in `configs/planned/experiments/`). Requesting one raises a clear
"planned, not enabled" error. They are never part of the primary experiments, API, dashboard or CLI.

**To enable one later:** set its `status` to `"active"` in `variants.py`, move its YAML from `configs/planned/algos/` to `configs/algos/`,
add it to the API/dashboard registries, add tests, and justify it in the methodology. `UHQDQN_ENABLE_PLANNED=1` is a developer
switch used only by the component tests.

| Entry | Family | Canonical flags | Requirement / research question |
|---|---|---|---|
| `dueling_dqn` | classical | see `variants.py` | Classical DQN with value/advantage streams Q=V+A-mean(A). Question: effect of dueling alone. Needs: pilot runs, 5 seeds, paired comparison vs dqn. |
| `per_dqn` | classical | see `variants.py` | Classical DQN with proportional prioritized replay (IS weights, beta annealing). Question: effect of PER alone. Needs: pilot runs, 5 seeds, paired comparison vs dqn. |
| `nstep_dqn` | classical | see `variants.py` | Classical DQN with 3-step returns that never cross episode boundaries. Question: effect of n-step alone. Needs: pilot runs, 5 seeds, paired comparison vs dqn. |
| `combined_dqn` | classical | see `variants.py` | Classical DQN + double + dueling + PER + n-step (Rainbow without C51/noisy). Isolates what C51 + noisy nets add to Rainbow. Needs: pilot runs, 5 seeds. |
| `classical_bottleneck_dqn` | control | see `variants.py` | Control for HQDQN: same encoder/decoder and n-wide bottleneck, circuit replaced by a classical Linear+tanh. Tests quantum vs classical feature extraction. Needs: 5 seeds vs dqn and hqdqn. |
| `double_hqdqn` | hybrid | see `variants.py` | HQDQN with the Double DQN target. Question: does Double DQN transfer to the hybrid model? Needs: methodology justification, 5 seeds, difference-in-differences vs double_dqn/dqn. |
| `dueling_hqdqn` | hybrid | see `variants.py` | HQDQN with value/advantage heads on the measured quantum features (shared circuit or separate circuits). Needs: methodology justification, placement study, 5 seeds. |
| `per_hqdqn` | hybrid | see `variants.py` | HQDQN with prioritized replay. Needs: methodology justification, 5 seeds, comparison vs per_dqn/dqn. |
| `nstep_hqdqn` | hybrid | see `variants.py` | HQDQN with 3-step returns. Needs: methodology justification, 5 seeds, comparison vs nstep_dqn/dqn. |
| `combined_hqdqn` | hybrid | see `variants.py` | HQDQN with double + dueling + PER + n-step. Needs: all single-technique results first, 5 seeds. |
| `frozen_hqdqn` | hybrid | see `variants.py` | Control: HQDQN whose circuit weights stay at their random initial values. Tests whether TRAINING the circuit matters. Needs: 5 seeds vs hqdqn. |

Techniques that exist as shared internals (used by Rainbow, available to HQDQN only as non-canonical developer settings):
dueling streams, prioritized replay, n-step returns, the Double DQN target, data re-uploading, separate-circuit dueling.
