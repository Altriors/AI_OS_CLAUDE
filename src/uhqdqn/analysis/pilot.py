"""Diagnostics of a finished experiment directory (built for the 32 pilot runs; works for any ``<root>/<env>/<algo>/seed_N`` tree).

Everything is computed from the files each run wrote (manifest, CSVs, final_eval.json). Nothing is estimated, interpolated or filled in:
a quantity that cannot be computed from the files is None / absent. Interpretation (why something happened) is NOT done here: this module only
produces measurements. Hypotheses belong in the written report and must be labelled as such.
"""
from __future__ import annotations

import math
import statistics as st
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..demo.monitor import _f, _i, read_csv_safe, read_json
from ..io_utils import read_manifest, read_text_shared, verify_manifest

TS = "%Y-%m-%dT%H:%M:%S"
EXPECTED_FILES = {"best.pt", "last.pt", "latest_model.pt", "config.yaml", "episodes.csv", "eval.csv", "final_eval.json", "progress.json", "run.log",
                  "run_manifest.json", "train_log.csv"}


def run_dirs(root: Path) -> List[Path]:
    return sorted(p for p in Path(root).glob("*/*/seed_*") if p.is_dir())


def _col(rows: List[Dict[str, str]], key: str) -> List[float]:
    return [v for v in (_f(r.get(key)) for r in rows) if v is not None]


def _med(v: Sequence[float]) -> Optional[float]:
    return st.median(v) if v else None


def inventory(d: Path, verify: bool = True) -> Dict[str, Any]:
    m = read_manifest(d) or {}
    files = {p.name for p in d.rglob("*") if p.is_file()}
    ok = None
    problems: List[str] = []
    if verify and m.get("status") == "completed":
        ok, problems = verify_manifest(d)
    sw = m.get("software") or {}
    return {"env": d.parts[-3], "algo": d.parts[-2], "seed": int(d.name.split("_")[1]), "status": m.get("status"), "env_steps": m.get("env_steps"),
            "budget": m.get("total_steps_budget"), "n_files": len(files), "missing_files": sorted(EXPECTED_FILES - files), "integrity_verified": ok,
            "integrity_problems": problems, "python": sw.get("python"), "torch": sw.get("torch"), "platform": sw.get("platform"), "resumed": bool(m.get("resume_steps")),
            "config_hash": m.get("config_hash"), "created_at": m.get("created_at"), "finished_at": m.get("finished_at")}


def stability(eval_rows: List[Dict[str, str]], final_last: Optional[float]) -> Dict[str, Any]:
    """Shape of the PERIODIC evaluation curve. 'peak' is the maximum of noisy estimates, so it is optimistic; the noise scale (std of the episodes
    behind the peak) is reported next to it."""
    pts = [(_i(r.get("global_step")), _f(r.get("mean_return")), _f(r.get("std_return")), _i(r.get("n_episodes"))) for r in eval_rows]
    pts = [p for p in pts if p[0] is not None and p[1] is not None]
    if not pts:
        return {}
    means = [p[1] for p in pts]
    k = max(range(len(means)), key=means.__getitem__)
    last3 = means[-3:]
    changes = [abs(b - a) for a, b in zip(means, means[1:])]
    return {"n_evals": len(pts), "eval_means": means, "eval_steps": [p[0] for p in pts], "peak": means[k], "peak_step": pts[k][0], "peak_episode_std": pts[k][2],
            "peak_n_episodes": pts[k][3], "periodic_final": means[-1], "drawdown": means[k] - means[-1], "std_last3": st.pstdev(last3) if len(last3) > 1 else None,
            "mean_abs_change": (sum(changes) / len(changes)) if changes else None, "final_eval_last": final_last,
            "final_minus_periodic_final": (final_last - means[-1]) if final_last is not None else None}


def learner_stats(train_rows: List[Dict[str, str]], clip: Optional[float] = None) -> Dict[str, Any]:
    """``clip`` = the run's agent.grad_clip_norm. The logged grad_norm is the norm BEFORE clipping (clip_grad_norm_ returns it) and each logged value is the mean over
    one logging window, so 'windows above clip' counts logging windows whose mean gradient norm exceeded the clipping threshold."""
    loss, gn, q = _col(train_rows, "loss"), _col(train_rows, "grad_norm"), _col(train_rows, "mean_q")
    return {"grad_windows": len(gn), "grad_windows_above_clip": (sum(1 for x in gn if x > clip) if clip is not None else None), "grad_clip_norm": clip,
            "loss_median": _med(loss), "loss_max": max(loss) if loss else None, "grad_norm_median": _med(gn), "grad_norm_max": max(gn) if gn else None,
            "mean_q_first": q[0] if q else None, "mean_q_last": q[-1] if q else None, "mean_q_maxabs": max(abs(x) for x in q) if q else None,
            "steps_per_s_median": _med(_col(train_rows, "steps_per_s"))}


def training_episodes(ep_rows: List[Dict[str, str]]) -> Dict[str, Any]:
    r = _col(ep_rows, "return")
    if not r:
        return {}
    succ = [_f(x.get("success")) for x in ep_rows]
    goal_eps = [(_i(x.get("episode")), _i(x.get("global_step")), _f(x.get("return"))) for x in ep_rows if _f(x.get("success")) == 1.0]
    n = len(r)
    cut = max(1, n // 5)
    return {"n_episodes": n, "return_min": min(r), "return_max": max(r), "return_mean_first20pct": sum(r[:cut]) / cut, "return_mean_last20pct": sum(r[-cut:]) / cut,
            "goal_episodes": len(goal_eps), "first_goal_step": goal_eps[0][1] if goal_eps else None, "epsilon_last": _f(ep_rows[-1].get("epsilon")),
            "success_flag_available": any(s is not None for s in succ)}


def run_metrics(d: Path, verify: bool = True) -> Dict[str, Any]:
    inv = inventory(d, verify)
    m = read_manifest(d) or {}
    fe = read_json(d / "final_eval.json") or {}
    last, best = fe.get("last") or {}, fe.get("best") or {}
    rt = m.get("runtime_seconds") or {}
    steps = _i(m.get("env_steps"))
    out = dict(inv)
    out.update({"final_mean": _f(last.get("mean_return")), "final_std": _f(last.get("std_return")), "final_success": _f(last.get("success_rate")),
                "final_episodes": len(last.get("returns") or []), "best_checkpoint_mean": _f(best.get("mean_return")), "runtime_total_s": _f(rt.get("total")),
                "runtime_train_s": _f(rt.get("train")), "runtime_eval_s": _f(rt.get("eval")),
                "ms_per_env_step": (1000.0 * rt["total"] / steps) if rt.get("total") and steps else None,
                "ms_per_update": (1000.0 * rt["train"] / m["gradient_updates"]) if rt.get("train") and m.get("gradient_updates") else None,
                "n_parameters": m.get("n_parameters"), "n_quantum_parameters": m.get("n_quantum_parameters"), "gradient_updates": m.get("gradient_updates")})
    out.update(stability(read_csv_safe(d / "eval.csv"), out["final_mean"]))
    try:
        import yaml
        clip = ((yaml.safe_load(read_text_shared(d / "config.yaml")) or {}).get("agent") or {}).get("grad_clip_norm")
    except (OSError, ValueError, AttributeError, Exception):  # a missing/malformed config only means the clip count is unavailable
        clip = None
    out.update(learner_stats(read_csv_safe(d / "train_log.csv"), _f(clip)))
    out.update(training_episodes(read_csv_safe(d / "episodes.csv")))
    return out


def action_gap_stats(run_dir: Path, n_states: int = 250, seed: int = 0) -> Dict[str, Any]:
    """Action-value structure of the FINAL checkpoint (last.pt) on ``n_states`` real states visited by a seeded uniform-random policy.

    mean_abs_q = mean |Q|; mean_action_gap = mean (best Q - second-best Q); relative_action_gap = gap / mean |Q|. A relative gap near 0 means the greedy action is
    barely preferred over the alternatives. These are NOT the states the trained policy visits (random-policy states), so compare checkpoints with each other, not with theory."""
    import numpy as np
    import torch
    from ..demo.registry import load_checkpoint_agent
    from ..envs import make_env
    cfg, agent, slug, _ = load_checkpoint_agent(Path(run_dir) / "checkpoints" / "last.pt")
    env = make_env(cfg.env)
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)
    S = []
    while len(S) < n_states:
        S.append(np.asarray(obs, dtype=np.float32))
        obs, _, term, trunc, _ = env.step(int(rng.integers(env.action_space.n)))
        if term or trunc:
            obs, _ = env.reset(seed=int(rng.integers(1 << 30)))
    env.close()
    with torch.no_grad(), agent.eval_mode():
        Q = agent.online.q_values(torch.as_tensor(np.stack(S))).cpu().numpy()
    srt = np.sort(Q, axis=1)
    gap, mq = float((srt[:, -1] - srt[:, -2]).mean()), float(np.abs(Q).mean())
    return {"mean_abs_q": mq, "mean_action_gap": gap, "relative_action_gap": (gap / mq) if mq > 0 else None, "q_states": n_states}


def concurrency(metrics: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Were runs executed at the same time? From created_at / finished_at (local clock strings). Overlap would contaminate wall-clock comparisons."""
    iv = []
    for r in metrics:
        try:
            iv.append((datetime.strptime(r["created_at"], TS), datetime.strptime(r["finished_at"], TS), r))
        except (TypeError, ValueError):
            continue
    ev = sorted([(a, 1) for a, _, _ in iv] + [(b, -1) for _, b, _ in iv], key=lambda x: (x[0], x[1]))
    cur = peak = 0
    for _, k in ev:
        cur += k
        peak = max(peak, cur)
    overlaps = sum(1 for a, b, r in iv for a2, b2, r2 in iv if r2 is not r and a2 < b and b2 > a) // 2
    first, last = (min(a for a, _, _ in iv), max(b for _, b, _ in iv)) if iv else (None, None)
    return {"n_with_timestamps": len(iv), "peak_simultaneous_runs": peak, "overlapping_pairs": overlaps, "first_start": first.isoformat() if first else None,
            "last_finish": last.isoformat() if last else None, "wall_span_h": ((last - first).total_seconds() / 3600) if first else None,
            "sum_of_run_totals_h": sum(r["runtime_total_s"] or 0 for r in metrics) / 3600}


def group_summary(metrics: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Per (env, algo): the per-seed values side by side (never averaged away) plus the mean. Descriptive only."""
    out = []
    keys = sorted({(r["env"], r["algo"]) for r in metrics})
    for env, algo in keys:
        rs = sorted([r for r in metrics if r["env"] == env and r["algo"] == algo], key=lambda r: r["seed"])
        g = lambda k: [r.get(k) for r in rs]  # noqa: E731
        fin = [x for x in g("final_mean") if x is not None]
        dd = [x for x in g("drawdown") if x is not None]
        ms = [x for x in g("ms_per_env_step") if x is not None]
        mu = [x for x in g("ms_per_update") if x is not None]
        out.append({"env": env, "algo": algo, "n_seeds": len(rs), "seeds": " ".join(str(r["seed"]) for r in rs),
                    "final_per_seed": " | ".join("—" if x is None else f"{x:.4g}" for x in g("final_mean")), "final_mean": (sum(fin) / len(fin)) if fin else None,
                    "final_success_per_seed": " | ".join("—" if x is None else f"{x:.2f}" for x in g("final_success")),
                    "best_checkpoint_per_seed": " | ".join("—" if x is None else f"{x:.4g}" for x in g("best_checkpoint_mean")),
                    "peak_per_seed": " | ".join("—" if x is None else f"{x:.4g}" for x in g("peak")), "drawdown_per_seed": " | ".join("—" if x is None else f"{x:.4g}" for x in g("drawdown")),
                    "drawdown_mean": (sum(dd) / len(dd)) if dd else None, "ms_per_env_step_per_seed": " | ".join("—" if x is None else f"{x:.2f}" for x in g("ms_per_env_step")),
                    "ms_per_env_step_mean": (sum(ms) / len(ms)) if ms else None, "ms_per_update_mean": (sum(mu) / len(mu)) if mu else None, "n_parameters": rs[0].get("n_parameters") if rs else None})
    return out


def ratios_within_env(summary: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Cost of each algorithm relative to DQN in the SAME environment (same time window on the same machine). Cross-environment wall-clock is not comparable."""
    out = []
    for env in sorted({r["env"] for r in summary}):
        base = next((r["ms_per_env_step_mean"] for r in summary if r["env"] == env and r["algo"] == "dqn"), None)
        for r in [x for x in summary if x["env"] == env]:
            out.append({"env": env, "algo": r["algo"], "ms_per_env_step_mean": r["ms_per_env_step_mean"],
                        "relative_to_dqn": (r["ms_per_env_step_mean"] / base) if (base and r["ms_per_env_step_mean"]) else None})
    return out


def formal_extrapolation(summary: List[Dict[str, Any]], formal_updates: Dict[str, int], n_seeds: int = 5) -> Dict[str, Any]:
    """Formal wall-clock extrapolated from THIS machine's pilot cost per gradient update x the formal run's number of updates x seeds.

    Two scenarios, because the pilot's per-update cost for the SAME algorithm varied between environments by roughly 3-5x for reasons these files cannot show
    (no run overlapped, train_freq and batch size were identical):  'measured' uses each environment's own pilot cost;  'fast' uses, for each algorithm, the
    lowest per-update cost the pilot ever achieved (what the machine can do when unloaded). Both are approximate: evaluation time is not added (it is a small
    fraction), and updates include the acting cost of the same step."""
    fastest: Dict[str, float] = {}
    for r in summary:
        if r.get("ms_per_update_mean") is not None:
            fastest[r["algo"]] = min(fastest.get(r["algo"], float("inf")), r["ms_per_update_mean"])
    rows, tot_m, tot_f = [], 0.0, 0.0
    for r in summary:
        n_upd, ms = formal_updates.get(r["env"]), r.get("ms_per_update_mean")
        if n_upd is None or ms is None:
            continue
        hm = ms / 1000.0 * n_upd * n_seeds / 3600.0
        hf = fastest[r["algo"]] / 1000.0 * n_upd * n_seeds / 3600.0
        tot_m += hm
        tot_f += hf
        rows.append({"env": r["env"], "algo": r["algo"], "formal_updates": n_upd, "pilot_ms_per_update_measured": ms, "pilot_ms_per_update_fastest": fastest[r["algo"]],
                     "hours_measured": hm, "hours_fast": hf})
    return {"rows": rows, "total_hours_measured": tot_m, "total_hours_fast": tot_f, "n_seeds": n_seeds}


def to_md_table(rows: List[Dict[str, Any]], cols: Sequence[str]) -> str:
    if not rows:
        return "_no data_\n"

    def f(v: Any) -> str:
        if v is None or v == "":
            return "—"
        if isinstance(v, float):
            return f"{v:.4g}" if math.isfinite(v) else "—"
        return str(v)
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols), *["| " + " | ".join(f(r.get(c)) for c in cols) + " |" for r in rows]]) + "\n"
