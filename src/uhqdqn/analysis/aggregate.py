"""Aggregate genuine run outputs (verified via manifests) into summaries, paired comparisons and learning curves.

Nothing here fabricates data: runs that are incomplete, locked, tampered with or non-canonical are EXCLUDED and listed.
A run's *label* is its ablation arm name when it has one, otherwise its algorithm name.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

from ..config import ALGOS, ALL_ALGOS, ENV_SLUGS
from ..io_utils import MANIFEST_NAME, read_manifest, read_text_shared, verify_manifest
from ..metrics import read_csv_rows
from .derived import derived_from_eval

ENV_ORDER = list(ENV_SLUGS)  # slugs
LOW_N = 5  # fewer seeds than this -> intervals are flagged as unreliable
N_BOOT = 10000


def label_sort_key(label: str) -> Tuple[int, str]:
    base = label.split("[")[0]
    return (ALL_ALGOS.index(base) if base in ALL_ALGOS else len(ALL_ALGOS), label)


def collect_runs(root, include_noncanonical: bool = False) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Scan ``root`` recursively. ``root`` may also be a list of directories (e.g. benchmark + ablation roots)."""
    roots = [Path(r) for r in (root if isinstance(root, (list, tuple)) else [root])]
    records: List[Dict[str, Any]] = []
    excluded: List[Dict[str, Any]] = []
    for r_ in roots:
        for mpath in sorted(r_.rglob(MANIFEST_NAME)):
            run_dir = mpath.parent
            ok, problems = verify_manifest(run_dir)
            m = read_manifest(run_dir) or {}
            if ok and not include_noncanonical and not m.get("canonical_algorithm", False):
                ok, problems = False, ["non-canonical feature flags (use --include-noncanonical to include)"]
            fe_path = run_dir / "final_eval.json"
            if ok and not fe_path.exists():
                ok, problems = False, ["final_eval.json missing"]
            if not ok:
                excluded.append({"run_dir": str(run_dir), "reason": "; ".join(problems)})
                continue
            fe = json.loads(read_text_shared(fe_path))
            rt = m.get("runtime_seconds", {})
            cfgd: Dict[str, Any] = {}
            try:
                cfgd = yaml.safe_load(read_text_shared(run_dir / "config.yaml")) or {}
            except (OSError, yaml.YAMLError):
                pass
            net = (cfgd.get("agent") or {}).get("network")
            q = cfgd.get("quantum") or {}
            hybrid = net in ("quantum", "classical_bottleneck")
            rec = {
                "env": m["env_slug"], "env_name": m["env"], "algo": m.get("arm") or m["algo"], "algo_base": m["algo"], "arm": m.get("arm"),
                "seed": m["seed"], "kind": m.get("kind"), "experiment": m.get("experiment_name"), "run_dir": str(run_dir),
                "env_steps": m.get("env_steps"), "gradient_updates": m.get("gradient_updates"),
                "n_parameters": m.get("n_parameters"), "n_trainable_parameters": m.get("n_trainable_parameters"),
                "n_quantum_parameters": m.get("n_quantum_parameters"),
                "runtime_total_s": rt.get("total"), "runtime_train_s": rt.get("train"), "runtime_eval_s": rt.get("eval"),
                "inference_ms": (fe.get("inference") or {}).get("per_action_ms_mean"),
                "network": net, "n_qubits": q.get("n_qubits") if hybrid else None, "n_layers": q.get("n_layers") if net == "quantum" else None,
                "last": fe["last"], "best": fe.get("best"),
            }
            rec.update(derived_from_eval(read_csv_rows(run_dir / "eval.csv")))
            records.append(rec)
    return records, excluded


def describe(values: Sequence[float], rng_seed: int = 12345) -> Dict[str, float]:
    v = np.asarray(values, dtype=float)
    n = len(v)
    out = {"n": n, "mean": float(v.mean()) if n else math.nan, "min": float(v.min()) if n else math.nan,
           "max": float(v.max()) if n else math.nan}
    if n >= 2:
        out["std"] = float(v.std(ddof=1))
        out["sem"] = out["std"] / math.sqrt(n)
        rng = np.random.default_rng(rng_seed)
        means = rng.choice(v, size=(N_BOOT, n), replace=True).mean(axis=1)
        out["ci_low"], out["ci_high"] = float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
    else:
        out.update(std=math.nan, sem=math.nan, ci_low=math.nan, ci_high=math.nan)
    return out


def _grouped(records: List[Dict[str, Any]]) -> Dict[Tuple[str, str], List[Dict[str, Any]]]:
    g: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for r in records:
        g.setdefault((r["env"], r["algo"]), []).append(r)
    for k in g:
        g[k].sort(key=lambda r: r["seed"])
    return g


def _ordered_keys(keys):
    return sorted(keys, key=lambda k: (ENV_ORDER.index(k[0]) if k[0] in ENV_ORDER else 99, label_sort_key(k[1])))


def _mean_or_blank(vals):
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else ""


def summarize(records: List[Dict[str, Any]], checkpoint: str = "last") -> List[Dict[str, Any]]:
    """One row per (env, label). Per-seed value = mean over that seed's final evaluation episodes."""
    rows = []
    g = _grouped(records)
    for key in _ordered_keys(g):
        runs = [r for r in g[key] if r.get(checkpoint)]
        if not runs:
            continue
        ret = describe([r[checkpoint]["mean_return"] for r in runs])
        suc = describe([r[checkpoint]["success_rate"] for r in runs])
        length = describe([r[checkpoint]["mean_length"] for r in runs])
        landed = [r[checkpoint]["landed_rate"] for r in runs if "landed_rate" in r[checkpoint]]
        rt_tr = describe([r["runtime_train_s"] for r in runs if r["runtime_train_s"] is not None])
        rt_all = describe([r["runtime_total_s"] for r in runs if r["runtime_total_s"] is not None])
        reached = [r["steps_to_success"] for r in runs if r.get("steps_to_success") is not None]
        rows.append({
            "env": key[0], "algo": key[1], "checkpoint": checkpoint, "n_seeds": len(runs), "seeds": " ".join(str(r["seed"]) for r in runs),
            "return_mean": ret["mean"], "return_std": ret["std"], "return_ci_low": ret["ci_low"], "return_ci_high": ret["ci_high"],
            "return_min": ret["min"], "return_max": ret["max"],
            "success_mean": suc["mean"], "success_std": suc["std"], "length_mean": length["mean"],
            "landed_mean": float(np.mean(landed)) if landed else "",
            "steps_to_success_mean": float(np.mean(reached)) if reached else "", "steps_to_success_reached": f"{len(reached)}/{len(runs)}",
            "auc_mean_return": _mean_or_blank([r.get("auc_mean_return") for r in runs]),
            "final_window_std": _mean_or_blank([r.get("final_window_std") for r in runs]),
            "steps_to_90pct_plateau": _mean_or_blank([r.get("steps_to_90pct_plateau") for r in runs]),
            "inference_ms": _mean_or_blank([r.get("inference_ms") for r in runs]),
            "runtime_train_s_mean": rt_tr["mean"], "runtime_total_s_mean": rt_all["mean"],
            "n_parameters": runs[0]["n_parameters"], "n_trainable_parameters": runs[0].get("n_trainable_parameters"),
            "n_quantum_parameters": runs[0].get("n_quantum_parameters"),
            "env_steps": runs[0]["env_steps"], "low_n_warning": len(runs) < LOW_N,
        })
    return rows


def _metric(r: Dict[str, Any], checkpoint: str, metric: str) -> Optional[float]:
    c = r.get(checkpoint)
    return None if not c else c[metric]


def pairwise(records: List[Dict[str, Any]], checkpoint: str = "last", labels: Optional[Sequence[str]] = None,
             metric: str = "mean_return") -> List[Dict[str, Any]]:
    """Paired (same seed => same evaluation start states) differences between labels (default: the four core algorithms)."""
    g = _grouped(records)
    labels = list(labels or ALGOS)
    rows = []
    envs = [e for e in ENV_ORDER if any(k[0] == e for k in g)]
    for env in envs:
        for i, a in enumerate(labels):
            for b in labels[i + 1:]:
                ra = {r["seed"]: _metric(r, checkpoint, metric) for r in g.get((env, a), []) if r.get(checkpoint)}
                rb = {r["seed"]: _metric(r, checkpoint, metric) for r in g.get((env, b), []) if r.get(checkpoint)}
                common = sorted(set(ra) & set(rb))
                if not common:
                    continue
                d = describe([ra[s] - rb[s] for s in common], rng_seed=777)
                rows.append({
                    "env": env, "a": a, "b": b, "metric": metric, "n_pairs": len(common), "mean_diff_a_minus_b": d["mean"],
                    "ci_low": d["ci_low"], "ci_high": d["ci_high"],
                    "ci_excludes_zero": (not math.isnan(d["ci_low"])) and (d["ci_low"] > 0 or d["ci_high"] < 0),
                    "low_n_warning": len(common) < LOW_N,
                })
    return rows


def learning_curves(records: List[Dict[str, Any]]) -> Dict[Tuple[str, str], Dict[str, np.ndarray]]:
    """Per (env, label): periodic-evaluation curves aggregated over seeds on their common step grid."""
    out: Dict[Tuple[str, str], Dict[str, np.ndarray]] = {}
    for key, runs in _grouped(records).items():
        per_run = []
        for r in runs:
            rows = read_csv_rows(Path(r["run_dir"]) / "eval.csv")
            if rows:
                per_run.append({int(float(x["global_step"])): (float(x["mean_return"]), float(x["success_rate"])) for x in rows})
        if not per_run:
            continue
        steps = sorted(set.intersection(*[set(p) for p in per_run]))
        if not steps:
            continue
        ret = np.array([[p[s][0] for s in steps] for p in per_run])
        suc = np.array([[p[s][1] for s in steps] for p in per_run])
        out[key] = {"steps": np.array(steps), "return_mean": ret.mean(0), "return_std": ret.std(0, ddof=1) if len(per_run) > 1 else np.zeros(len(steps)),
                    "success_mean": suc.mean(0), "success_std": suc.std(0, ddof=1) if len(per_run) > 1 else np.zeros(len(steps)),
                    "n": np.array([len(per_run)] * len(steps))}
    return out
