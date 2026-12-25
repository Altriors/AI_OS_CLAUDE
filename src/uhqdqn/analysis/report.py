"""Build tables, plots and a Markdown report from real results. Contains no hard-coded numbers or conclusions."""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Dict, List

from ..config import ENV_SLUGS
from .ablation import FEATURE_EXTRACTION_LABELS, improvement_effects, scaling_table
from .aggregate import collect_runs, learning_curves, pairwise, summarize
from .plotting import plot_effects, plot_final_performance, plot_learning_curves, plot_runtime, plot_scaling


def _write_csv(path: Path, rows: List[Dict[str, Any]], fields: List[str] | None = None) -> None:
    fields = fields or (list(rows[0].keys()) if rows else [])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _f(x: Any, nd: int = 3) -> str:
    if x == "" or x is None:
        return "-"
    if isinstance(x, float):
        return "nan" if math.isnan(x) else f"{x:.{nd}f}"
    return str(x)


def _md_table(rows: List[Dict[str, Any]], cols: List[str]) -> str:
    if not rows:
        return "_no data_\n"
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(_f(r.get(c)) for c in cols) + " |")
    return "\n".join(out) + "\n"


def generate_report(root, out_dir: Path, include_noncanonical: bool = False) -> Dict[str, Any]:
    """``root``: a directory (searched recursively) or a list of directories, e.g. the benchmark and ablation roots."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records, excluded = collect_runs(root, include_noncanonical)
    summary_last = summarize(records, "last")
    summary_best = summarize(records, "best")
    pw = pairwise(records, "last")
    curves = learning_curves(records)
    present = {r["algo"] for r in records}
    pw_feat = pairwise(records, "last", [l for l in FEATURE_EXTRACTION_LABELS if l in present]) if len(present & set(FEATURE_EXTRACTION_LABELS)) >= 2 else []
    effects = improvement_effects(records, "mean_return") + improvement_effects(records, "success_rate")
    sc_q, sc_l = scaling_table(records, "n_qubits"), scaling_table(records, "n_layers")
    sc_q = sc_q if len({r["n_qubits"] for r in sc_q}) > 1 else []
    sc_l = sc_l if len({r["n_layers"] for r in sc_l}) > 1 else []

    _write_csv(out_dir / "summary_last.csv", summary_last)
    _write_csv(out_dir / "summary_best.csv", summary_best)
    _write_csv(out_dir / "pairwise_last.csv", pw)
    _write_csv(out_dir / "excluded_runs.csv", excluded, ["run_dir", "reason"])
    _write_csv(out_dir / "runs_index.csv", [{k: v for k, v in r.items() if k not in ("last", "best")} | {
        "final_return": r["last"]["mean_return"], "final_success": r["last"]["success_rate"]} for r in records])
    _write_csv(out_dir / "feature_extraction_pairwise.csv", pw_feat)
    _write_csv(out_dir / "improvement_effects.csv", effects)
    _write_csv(out_dir / "scaling_n_qubits.csv", sc_q)
    _write_csv(out_dir / "scaling_n_layers.csv", sc_l)
    plots = (plot_learning_curves(curves, out_dir) + plot_final_performance(records, summary_last, out_dir) + plot_runtime(summary_last, out_dir)
             + plot_effects([e for e in effects if e["metric"] == "mean_return"], out_dir) + plot_scaling(sc_q, "n_qubits", out_dir)
             + plot_scaling(sc_l, "n_layers", out_dir))

    cols = ["env", "algo", "n_seeds", "return_mean", "return_std", "return_ci_low", "return_ci_high", "success_mean", "length_mean", "landed_mean", "runtime_train_s_mean", "n_parameters"]
    eff_cols = ["env", "algo", "n_seeds", "steps_to_success_mean", "steps_to_success_reached", "auc_mean_return", "final_window_std", "steps_to_90pct_plateau",
                "inference_ms", "runtime_train_s_mean", "n_parameters", "n_trainable_parameters", "n_quantum_parameters"]
    lines = [
        "# Results report (generated from actual run outputs)", "",
        f"Source directory: `{root}`  |  completed & verified runs: **{len(records)}**  |  excluded runs: **{len(excluded)}**", "",
        "All numbers below are read from verified run directories; nothing is estimated or filled in. "
        "See `docs/METHODOLOGY.md` for definitions (per-seed value = mean over the final-evaluation episodes of the **last** checkpoint; "
        "CI = 95% percentile bootstrap over seeds).", "",
        "## Final performance (last checkpoint) per environment and algorithm", "", _md_table(summary_last, cols),
        "Rows flagged `low_n_warning` in the CSV have fewer than 5 seeds: intervals are unreliable and **no ranking should be inferred**.", "",
        "## Efficiency, convergence, inference time and parameter counts (last checkpoint)", "",
        "`steps_to_success`: first periodic evaluation with >= 50% successful episodes (mean over seeds that reached it; see `steps_to_success_reached`). "
        "`auc_mean_return`: time-averaged evaluation return. `final_window_std`: std of the last 3 evaluations (stability). "
        "`steps_to_90pct_plateau`: steps until 90% of the improvement over the untrained policy. `inference_ms`: CPU latency per greedy action.", "",
        _md_table(summary_last, eff_cols), "",
        "## Best-periodic-evaluation checkpoint (secondary; optimistically biased by selection)", "", _md_table(summary_best, cols), "",
        "## Quantum vs classical feature extraction (paired differences in final return)", "",
        _md_table(pw_feat, ["env", "a", "b", "n_pairs", "mean_diff_a_minus_b", "ci_low", "ci_high", "ci_excludes_zero", "low_n_warning"]), "",
        "## Do classical improvements transfer to the hybrid model?", "",
        "effect = final metric with the improvement minus without it, paired over seeds. `did` = effect_hybrid - effect_classical "
        "(positive: the improvement helps the hybrid model more). 95% bootstrap CIs.", "",
        _md_table(effects, ["env", "improvement", "metric", "n_seeds", "effect_classical", "effect_classical_ci_low", "effect_classical_ci_high",
                            "effect_hybrid", "effect_hybrid_ci_low", "effect_hybrid_ci_high", "did", "did_ci_low", "did_ci_high", "did_ci_excludes_zero", "low_n_warning"]), "",
        "## Qubit count (HQDQN, 2 layers)", "", _md_table(sc_q, ["env", "n_qubits", "n_seeds", "return_mean", "return_std", "return_ci_low", "return_ci_high", "success_mean", "runtime_train_s_mean", "n_quantum_parameters"]), "",
        "## Circuit depth (HQDQN, 4 qubits)", "", _md_table(sc_l, ["env", "n_layers", "n_seeds", "return_mean", "return_std", "return_ci_low", "return_ci_high", "success_mean", "runtime_train_s_mean", "n_quantum_parameters"]), "",
        "## Paired differences between algorithms (same seeds, final mean return, a - b)", "",
        _md_table(pw, ["env", "a", "b", "n_pairs", "mean_diff_a_minus_b", "ci_low", "ci_high", "ci_excludes_zero", "low_n_warning"]), "",
        "## Figures", "", *[f"![{p.stem}]({p.name})" for p in plots], "",
        "## Excluded runs", "", _md_table(excluded, ["run_dir", "reason"]), "",
        "## Interpretation guardrails", "",
        "* A passing test-suite does not show learning; only the tables/figures above (from real runs) do.",
        "* Compare algorithms only where the number of seeds is adequate and CIs of paired differences exclude zero.",
        "* HQDQN is executed on a classical simulator; run-time columns include simulator overhead and say nothing about quantum hardware.",
        "* Hypotheses (e.g. any quantum advantage) remain untested unless supported by the data above.", "",
    ]
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return {"n_runs": len(records), "n_excluded": len(excluded), "out_dir": str(out_dir), "files": sorted(p.name for p in out_dir.iterdir())}
