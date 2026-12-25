"""Tables that answer the research question: do classical DQN improvements transfer to the hybrid quantum-classical DQN?"""
from __future__ import annotations

import math
from typing import Any, Dict, List

import numpy as np

from .aggregate import ENV_ORDER, LOW_N, _grouped, describe

# improvement -> (classical baseline, classical + improvement, hybrid baseline, hybrid + improvement)
IMPROVEMENTS = {
    "double": ("dqn", "double_dqn", "hqdqn", "double_hqdqn"),
    "dueling": ("dqn", "dueling_dqn", "hqdqn", "dueling_hqdqn"),
    "per": ("dqn", "per_dqn", "hqdqn", "per_hqdqn"),
    "nstep": ("dqn", "nstep_dqn", "hqdqn", "nstep_hqdqn"),
    "combined": ("dqn", "combined_dqn", "hqdqn", "combined_hqdqn"),
}
FEATURE_EXTRACTION_LABELS = ["dqn", "classical_bottleneck_dqn", "hqdqn", "frozen_hqdqn"]


def improvement_effects(records: List[Dict[str, Any]], metric: str = "mean_return", checkpoint: str = "last") -> List[Dict[str, Any]]:
    """Per environment and improvement: effect in the classical family, effect in the hybrid family, and their difference.

    effect_c = R(classical+X) - R(classical),  effect_h = R(hybrid+X) - R(hybrid),  DiD = effect_h - effect_c.
    All quantities are PAIRED over seeds present in all four runs (identical evaluation start states).
    A positive DiD means the improvement helps the hybrid model MORE than it helps the classical one.
    """
    g = _grouped(records)
    rows = []
    for env in [e for e in ENV_ORDER if any(k[0] == e for k in g)]:
        for name, (bc, vc, bh, vh) in IMPROVEMENTS.items():
            per = {}
            for lab in (bc, vc, bh, vh):
                per[lab] = {r["seed"]: r[checkpoint][metric] for r in g.get((env, lab), []) if r.get(checkpoint)}
            common = sorted(set.intersection(*[set(v) for v in per.values()]))
            if not common:
                continue
            ec = np.array([per[vc][s] - per[bc][s] for s in common])
            eh = np.array([per[vh][s] - per[bh][s] for s in common])
            dc, dh, dd = describe(ec, 1), describe(eh, 2), describe(eh - ec, 3)
            rows.append({
                "env": env, "improvement": name, "metric": metric, "n_seeds": len(common),
                "effect_classical": dc["mean"], "effect_classical_ci_low": dc["ci_low"], "effect_classical_ci_high": dc["ci_high"],
                "effect_hybrid": dh["mean"], "effect_hybrid_ci_low": dh["ci_low"], "effect_hybrid_ci_high": dh["ci_high"],
                "did": dd["mean"], "did_ci_low": dd["ci_low"], "did_ci_high": dd["ci_high"],
                "did_ci_excludes_zero": (not math.isnan(dd["ci_low"])) and (dd["ci_low"] > 0 or dd["ci_high"] < 0),
                "low_n_warning": len(common) < LOW_N,
            })
    return rows


def scaling_table(records: List[Dict[str, Any]], vary: str, checkpoint: str = "last") -> List[Dict[str, Any]]:
    """Final performance of plain HQDQN as the number of qubits (n_layers fixed at 2) or layers (n_qubits fixed at 4) varies."""
    assert vary in ("n_qubits", "n_layers")
    fixed_key, fixed_val = ("n_layers", 2) if vary == "n_qubits" else ("n_qubits", 4)
    groups: Dict[tuple, List[Dict[str, Any]]] = {}
    for r in records:
        if r["algo_base"] == "hqdqn" and r.get(fixed_key) == fixed_val and r.get(vary) is not None and r.get(checkpoint):
            groups.setdefault((r["env"], r[vary]), []).append(r)
    rows = []
    for (env, val) in sorted(groups, key=lambda k: (ENV_ORDER.index(k[0]) if k[0] in ENV_ORDER else 99, k[1])):
        runs = groups[(env, val)]
        ret = describe([r[checkpoint]["mean_return"] for r in runs])
        suc = describe([r[checkpoint]["success_rate"] for r in runs])
        rt = describe([r["runtime_train_s"] for r in runs if r["runtime_train_s"] is not None])
        rows.append({"env": env, vary: val, "n_seeds": len(runs), "return_mean": ret["mean"], "return_std": ret["std"],
                     "return_ci_low": ret["ci_low"], "return_ci_high": ret["ci_high"], "success_mean": suc["mean"],
                     "runtime_train_s_mean": rt["mean"], "n_quantum_parameters": runs[0].get("n_quantum_parameters"),
                     "low_n_warning": len(runs) < LOW_N})
    return rows
