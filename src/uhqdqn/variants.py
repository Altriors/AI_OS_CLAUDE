"""Registry of algorithms (pure data; no dependencies).

TWO TIERS
* ACTIVE  - exactly four main algorithms, the only ones the framework, CLI, API, dashboard and primary experiments see:
            DQN, Double DQN, Rainbow DQN and HQDQN (our proposed hybrid quantum-classical algorithm).
* PLANNED - eleven further entries that are RETAINED in the project design (flags, controls, requirements) but are not
            enabled: they are not implemented as algorithms, trained or evaluated, and are never part of the primary comparison.
            Requesting one raises a clear "planned" error. Enabling one later = change its ``status`` to "active" and add tests
            (see docs/PLANNED_VARIANTS.md). ``UHQDQN_ENABLE_PLANNED=1`` is a developer switch used only by the component tests.

A variant fixes a *canonical* combination of: network family + the four shared DQN techniques (``use_double``, ``use_dueling``,
``use_per``, ``use_nstep``). The techniques themselves live INSIDE the algorithms that use them (Rainbow uses all of them together).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Tuple

NSTEP_DEFAULT = 3
NETWORKS = ("classical", "quantum", "classical_bottleneck", "rainbow")


@dataclass(frozen=True)
class VariantSpec:
    name: str
    family: str  # classical | hybrid | bottleneck | rainbow
    double: bool = False
    dueling: bool = False
    prioritized: bool = False
    n_step: int = 1
    double_locked: bool = False  # True: contradicting `double` is an error (the name encodes it)
    train_circuit: bool = True  # canonical value of quantum.train_circuit (False => frozen-circuit control)
    description: str = ""
    status: str = "planned"  # "active" | "planned"
    requirements: str = ""  # for planned entries: what must hold before it may be enabled

    @property
    def network(self) -> str:
        return {"classical": "classical", "hybrid": "quantum", "bottleneck": "classical_bottleneck", "rainbow": "rainbow"}[self.family]


def _v(**kw) -> Tuple[str, VariantSpec]:
    return kw["name"], VariantSpec(**kw)


VARIANTS: Dict[str, VariantSpec] = dict([
    _v(name="dqn", family="classical", double_locked=True, description="Standard DQN", status="active"),
    _v(name="double_dqn", family="classical", double=True, double_locked=True, description="Double DQN", status="active"),
    _v(name="dueling_dqn", family="classical", dueling=True, description="DQN + dueling head", requirements='Classical DQN with value/advantage streams Q=V+A-mean(A). Research question: effect of dueling alone. Needs: pilot runs, 5 seeds, paired comparison against dqn.'),
    _v(name="per_dqn", family="classical", prioritized=True, description="DQN + prioritized replay", requirements='Classical DQN with proportional prioritized replay (IS weights, beta annealing). Research question: effect of PER alone. Needs: pilot runs, 5 seeds, paired comparison against dqn.'),
    _v(name="nstep_dqn", family="classical", n_step=NSTEP_DEFAULT, description="DQN + n-step returns", requirements='Classical DQN with 3-step returns that never cross episode boundaries. Research question: effect of n-step alone. Needs: pilot runs, 5 seeds, paired comparison against dqn.'),
    _v(name="combined_dqn", family="classical", double=True, dueling=True, prioritized=True, n_step=NSTEP_DEFAULT,
       double_locked=True, description="DQN + double + dueling + PER + n-step (Rainbow without C51/noisy)", requirements='Classical DQN + double + dueling + PER + n-step (Rainbow without C51/noisy). Isolates what C51+noisy nets add to Rainbow. Needs: pilot runs, 5 seeds.'),
    _v(name="classical_bottleneck_dqn", family="bottleneck", description="Control: same trunk and n-qubit bottleneck, circuit replaced by a classical layer", requirements='Control for HQDQN: same encoder/decoder and n-wide bottleneck, circuit replaced by a classical Linear+tanh. Tests quantum vs classical feature extraction. Needs: 5 seeds against dqn and hqdqn.'),
    _v(name="hqdqn", family="hybrid", description="Hybrid quantum DQN (proposed algorithm)", status="active"),
    _v(name="double_hqdqn", family="hybrid", double=True, double_locked=True, description="HQDQN + Double DQN target", requirements='HQDQN with the Double DQN target. Research question: does Double DQN transfer to the hybrid model? Needs: methodology justification, 5 seeds, paired difference-in-differences against double_dqn/dqn.'),
    _v(name="dueling_hqdqn", family="hybrid", dueling=True, description="HQDQN + dueling heads on the quantum features", requirements='HQDQN with value/advantage heads on the measured quantum features (placements: shared circuit or separate circuits). Needs: methodology justification, placement study, 5 seeds.'),
    _v(name="per_hqdqn", family="hybrid", prioritized=True, description="HQDQN + prioritized replay", requirements='HQDQN with prioritized replay. Needs: methodology justification, 5 seeds, comparison against per_dqn/dqn.'),
    _v(name="nstep_hqdqn", family="hybrid", n_step=NSTEP_DEFAULT, description="HQDQN + n-step returns", requirements='HQDQN with 3-step returns. Needs: methodology justification, 5 seeds, comparison against nstep_dqn/dqn.'),
    _v(name="combined_hqdqn", family="hybrid", double=True, dueling=True, prioritized=True, n_step=NSTEP_DEFAULT,
       double_locked=True, description="HQDQN + double + dueling + PER + n-step", requirements='HQDQN with double + dueling + PER + n-step. Needs: all single-technique results first, 5 seeds.'),
    _v(name="frozen_hqdqn", family="hybrid", train_circuit=False, description="Control: HQDQN with a fixed random (untrained) circuit", requirements='Control: HQDQN whose circuit weights stay at their random initial values. Tests whether TRAINING the circuit matters. Needs: 5 seeds against hqdqn.'),
    _v(name="rainbow", family="rainbow", double=True, dueling=True, prioritized=True, n_step=NSTEP_DEFAULT, double_locked=True,
       description="Rainbow DQN (double + dueling + PER + n-step + C51 + noisy nets)", status="active"),
])
ACTIVE_ALGOS = ("dqn", "double_dqn", "hqdqn", "rainbow")  # exactly four main algorithms
CORE_ALGOS = ACTIVE_ALGOS  # backwards-compatible alias
ALL_ALGOS = tuple(VARIANTS)  # design records: the 4 active + 11 planned (15)
PLANNED_ALGOS = tuple(n for n in VARIANTS if VARIANTS[n].status == "planned")
assert set(n for n in VARIANTS if VARIANTS[n].status == "active") == set(ACTIVE_ALGOS) and len(PLANNED_ALGOS) == 11


def planned_enabled() -> bool:
    return os.environ.get("UHQDQN_ENABLE_PLANNED") == "1"


def available_algos() -> Tuple[str, ...]:
    """Algorithms the framework will actually build: the four active ones (+ planned ones only under the developer switch)."""
    return ALL_ALGOS if planned_enabled() else ACTIVE_ALGOS


def planned_error(algo: str) -> str:
    return (f"'{algo}' is a PLANNED variant (retained in the project design, not enabled). The active algorithms are {list(ACTIVE_ALGOS)}. "
            f"See docs/PLANNED_VARIANTS.md.")
