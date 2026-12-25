"""Extra analysis for the FORMAL benchmark, built on top of analysis.aggregate (it does not replace it).

All functions take the verified run records produced by ``aggregate.collect_runs`` and return plain rows (list of dicts), so every number
is traceable to run files. Nothing is estimated and nothing is filled in.
"""
from __future__ import annotations

import math
from itertools import product
from typing import Any, Dict, List, Optional, Sequence

from .aggregate import ENV_ORDER, _grouped, _metric, label_sort_key, pairwise, summarize
from ..config import ACTIVE_ALGOS

ALGO_ORDER = list(ACTIVE_ALGOS)


def best_worst_seed(records: List[Dict[str, Any]], checkpoint: str = "last", metric: str = "mean_return") -> List[Dict[str, Any]]:
    """Per (environment, algorithm): best and worst seed on the final metric, plus the spread. Seeds are never dropped."""
    rows = []
    g = _grouped(records)
    for env in [e for e in ENV_ORDER if any(k[0] == e for k in g)]:
        for algo in sorted({k[1] for k in g if k[0] == env}, key=label_sort_key):
            per = {r["seed"]: _metric(r, checkpoint, metric) for r in g[(env, algo)] if r.get(checkpoint)}
            per = {s: v for s, v in per.items() if v is not None}
            if not per:
                continue
            best, worst = max(per, key=per.get), min(per, key=per.get)
            vals = list(per.values())
            mean = sum(vals) / len(vals)
            rows.append({"env": env, "algo": algo, "metric": metric, "n_seeds": len(per), "best_seed": best, "best_value": per[best],
                         "worst_seed": worst, "worst_value": per[worst], "range": per[best] - per[worst], "mean": mean,
                         "per_seed": " ".join(f"{s}:{per[s]:.4g}" for s in sorted(per))})
    return rows


def exact_signflip_p(diffs: Sequence[float]) -> Optional[float]:
    """Exact two-sided paired sign-flip permutation test on the mean difference. None when n > 20 (use a larger-sample method) or n == 0.
    With n paired seeds the smallest attainable two-sided p is 2 / 2**n (n = 5 -> 0.0625): five seeds can never reach p < 0.05."""
    d = [float(x) for x in diffs]
    n = len(d)
    if n == 0 or n > 20:
        return None
    obs = abs(sum(d)) / n
    hits = 0
    for signs in product((1.0, -1.0), repeat=n):
        if abs(sum(s * x for s, x in zip(signs, d))) / n >= obs - 1e-12:
            hits += 1
    return hits / 2 ** n


def pairwise_exact(records: List[Dict[str, Any]], checkpoint: str = "last", metric: str = "mean_return",
                   labels: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
    """Paired differences (same seed) between algorithms with the exact sign-flip p-value and the smallest attainable p for that n."""
    g = _grouped(records)
    labels = list(labels or ALGO_ORDER)
    rows = []
    for env in [e for e in ENV_ORDER if any(k[0] == e for k in g)]:
        for i, a in enumerate(labels):
            for b in labels[i + 1:]:
                ra = {r["seed"]: _metric(r, checkpoint, metric) for r in g.get((env, a), []) if r.get(checkpoint)}
                rb = {r["seed"]: _metric(r, checkpoint, metric) for r in g.get((env, b), []) if r.get(checkpoint)}
                common = sorted(s for s in set(ra) & set(rb) if ra[s] is not None and rb[s] is not None)
                if not common:
                    continue
                d = [ra[s] - rb[s] for s in common]
                rows.append({"env": env, "a": a, "b": b, "metric": metric, "n_pairs": len(common), "mean_diff_a_minus_b": sum(d) / len(d),
                             "wins_a": sum(1 for x in d if x > 0), "wins_b": sum(1 for x in d if x < 0), "p_exact_two_sided": exact_signflip_p(d),
                             "min_attainable_p": 2 / 2 ** len(d), "can_reach_p_lt_0_05": 2 / 2 ** len(d) < 0.05})
    return rows


def cost_table(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Computational cost per (environment, algorithm). Wall-clock depends on the machine and on what else was running; HQDQN time includes
    classical circuit simulation and says nothing about quantum hardware."""
    g = _grouped(records)
    rows = []
    for env in [e for e in ENV_ORDER if any(k[0] == e for k in g)]:
        base = [r["runtime_total_s"] for r in g.get((env, "dqn"), []) if r.get("runtime_total_s")]
        base_mean = sum(base) / len(base) if base else None
        for algo in sorted({k[1] for k in g if k[0] == env}, key=label_sort_key):
            rs = g[(env, algo)]
            tot = [r["runtime_total_s"] for r in rs if r.get("runtime_total_s") is not None]
            trn = [r["runtime_train_s"] for r in rs if r.get("runtime_train_s") is not None]
            steps = [r["env_steps"] for r in rs if r.get("env_steps")]
            inf = [r["inference_ms"] for r in rs if r.get("inference_ms") is not None]
            params = [r["n_parameters"] for r in rs if r.get("n_parameters") is not None]
            mean = lambda v: (sum(v) / len(v)) if v else None  # noqa: E731
            per_1k = [r["runtime_train_s"] / (r["env_steps"] / 1000.0) for r in rs if r.get("runtime_train_s") is not None and r.get("env_steps")]
            rows.append({"env": env, "algo": algo, "n_runs": len(rs), "runtime_total_s_mean": mean(tot), "runtime_train_s_mean": mean(trn),
                         "train_s_per_1k_steps": mean(per_1k), "inference_ms_per_action": mean(inf), "n_parameters": mean(params),
                         "runtime_relative_to_dqn": (mean(tot) / base_mean) if (tot and base_mean) else None})
    return rows


def rank_table(records: List[Dict[str, Any]], checkpoint: str = "last", metric: str = "mean_return") -> List[Dict[str, Any]]:
    """Descriptive cross-environment summary: rank of each algorithm per environment by mean final value (1 = best) and the mean rank over the
    environments where ALL algorithms have results. Ranks are descriptive; they carry no significance statement."""
    rows = [r for r in summarize(records, checkpoint)]
    per_env: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        per_env.setdefault(r["env"], []).append(r)
    out, complete = [], [e for e, rs in per_env.items() if {x["algo"] for x in rs} >= set(ALGO_ORDER)]
    ranks: Dict[str, List[float]] = {a: [] for a in ALGO_ORDER}
    for env in [e for e in ENV_ORDER if e in per_env]:
        rs = sorted(per_env[env], key=lambda x: -x["return_mean"])
        for i, x in enumerate(rs, 1):
            out.append({"env": env, "algo": x["algo"], "rank": i, "of": len(rs), "return_mean": x["return_mean"], "success_mean": x["success_mean"], "n_seeds": x["n_seeds"]})
            if env in complete and x["algo"] in ranks:
                ranks[x["algo"]].append(i)
    for a in ALGO_ORDER:
        if ranks[a]:
            out.append({"env": f"MEAN RANK over {len(complete)} complete environment(s)", "algo": a, "rank": sum(ranks[a]) / len(ranks[a]), "of": len(ALGO_ORDER),
                        "return_mean": None, "success_mean": None, "n_seeds": None})
    return out


def to_latex(rows: List[Dict[str, Any]], cols: Sequence[str], caption: str, label: str, digits: int = 3) -> str:
    """booktabs table. Missing values are written as '--' (never 0)."""
    def cell(v: Any) -> str:
        if v is None or v == "" or (isinstance(v, float) and not math.isfinite(v)):
            return "--"
        if isinstance(v, bool):
            return "yes" if v else "no"
        if isinstance(v, float):
            return f"{v:.{digits}g}"
        return str(v).replace("_", r"\_")
    head = " & ".join(c.replace("_", r"\_") for c in cols)
    body = "\n".join(" & ".join(cell(r.get(c)) for c in cols) + r" \\" for r in rows)
    return ("\\begin{table}[ht]\n\\centering\n\\small\n\\begin{tabular}{" + "l" * len(cols) + "}\n\\toprule\n" + head + " \\\\\n\\midrule\n" + body +
            f"\n\\bottomrule\n\\end{{tabular}}\n\\caption{{{caption}}}\n\\label{{{label}}}\n\\end{{table}}\n")


def provenance_banner(records: List[Dict[str, Any]], expected_runs: Optional[int]) -> str:
    """A banner that stops pilot or incomplete data from being read as final evidence."""
    kinds = sorted({str(r.get("kind")) for r in records})
    n = len(records)
    lines = []
    if kinds != ["formal"]:
        lines.append(f"> **NOT FINAL EVIDENCE: these runs are of kind {', '.join(kinds) or 'none'}, not `formal`. Pilot / development results are short-budget "
                     "runs and must not be used for the research conclusions.**")
    if expected_runs is not None and n < expected_runs:
        lines.append(f"> **INCOMPLETE: {n} of {expected_runs} planned runs are verified and completed. Do not draw conclusions from a partial benchmark.**")
    elif expected_runs is not None and kinds == ["formal"]:
        lines.append(f"> Complete: all {expected_runs} planned formal runs are verified and completed.")
    return "\n".join(lines)
