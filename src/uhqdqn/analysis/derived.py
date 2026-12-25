"""Metrics derived post-hoc from a run's existing eval.csv (no change to the training-time file schema)."""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

SUCCESS_RATE_FOR_EFFICIENCY = 0.5  # sample efficiency: first periodic evaluation in which >= 50% of episodes succeeded
FINAL_WINDOW = 3                   # convergence window: last 3 periodic evaluations


def derived_from_eval(rows: List[Dict[str, str]]) -> Dict[str, Any]:
    """rows: parsed eval.csv rows. Returns sample-efficiency / convergence / AUC statistics (None when undefined)."""
    if not rows:
        return {k: None for k in ("steps_to_success", "auc_mean_return", "final_window_mean", "final_window_std", "steps_to_90pct_plateau")}
    steps = np.array([float(r["global_step"]) for r in rows])
    ret = np.array([float(r["mean_return"]) for r in rows])
    suc = np.array([float(r["success_rate"]) for r in rows])
    hit = np.nonzero(suc >= SUCCESS_RATE_FOR_EFFICIENCY)[0]
    out: Dict[str, Any] = {"steps_to_success": float(steps[hit[0]]) if hit.size else None}
    out["auc_mean_return"] = float(np.trapezoid(ret, steps) / (steps[-1] - steps[0])) if len(steps) >= 2 and steps[-1] > steps[0] else None
    win = ret[-FINAL_WINDOW:]
    out["final_window_mean"], out["final_window_std"] = float(win.mean()), float(win.std())
    base, plateau = ret[0], out["final_window_mean"]
    if plateau > base:
        target = base + 0.9 * (plateau - base)
        idx = np.nonzero(ret >= target)[0]
        out["steps_to_90pct_plateau"] = float(steps[idx[0]]) if idx.size else None
    else:
        out["steps_to_90pct_plateau"] = None  # no improvement over the untrained policy: convergence undefined
    return out
