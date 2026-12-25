"""Final-research analysis of the formal benchmark: the standard report (scripts/analyze.py) PLUS best/worst seed, success-rate comparisons,
exact paired tests, computational cost, cross-environment ranks and LaTeX tables. Reads only verified completed runs; writes only to --out.

  python scripts/analyze_formal.py --root outputs/formal/formal_v1 --out analysis/formal_v1 --expect-runs 80
  python scripts/analyze_formal.py --root outputs/pilot/pilot_v1 --out analysis/pilot_v1      # allowed, but the report is stamped NOT FINAL EVIDENCE

Unfinished, locked, tampered or non-canonical runs are excluded (excluded_runs.csv), never counted as zero.
"""
import _bootstrap  # noqa: F401
import argparse
import sys
from pathlib import Path

from uhqdqn.analysis.aggregate import collect_runs, pairwise, summarize
from uhqdqn.analysis.formal import (best_worst_seed, cost_table, pairwise_exact, provenance_banner, rank_table, to_latex)
from uhqdqn.analysis.report import _write_csv, generate_report


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True, help="directory searched recursively for run directories")
    p.add_argument("--out", required=True)
    p.add_argument("--expect-runs", type=int, default=None, help="number of runs the experiment plans (80 for the formal benchmark)")
    a = p.parse_args()
    out = Path(a.out)
    info = generate_report(Path(a.root), out)
    records, _ = collect_runs(Path(a.root))
    summary = summarize(records, "last")
    bw = best_worst_seed(records) + best_worst_seed(records, metric="success_rate")
    pw_succ = pairwise(records, "last", metric="success_rate")
    pw_exact = pairwise_exact(records, "last", "mean_return")
    cost = cost_table(records)
    ranks = rank_table(records)
    _write_csv(out / "best_worst_seed.csv", bw)
    _write_csv(out / "pairwise_success_rate.csv", pw_succ)
    _write_csv(out / "pairwise_exact_tests.csv", pw_exact)
    _write_csv(out / "computational_cost.csv", cost)
    _write_csv(out / "environment_ranks.csv", ranks)
    sum_cols = ["env", "algo", "n_seeds", "return_mean", "return_std", "return_ci_low", "return_ci_high", "success_mean", "runtime_train_s_mean"]
    tex = [to_latex(summary, sum_cols, "Final evaluation of the last checkpoint: mean over seeds (std across seeds, 95\\% bootstrap CI).", "tab:final-performance"),
           to_latex(pw_exact, ["env", "a", "b", "n_pairs", "mean_diff_a_minus_b", "wins_a", "wins_b", "p_exact_two_sided", "min_attainable_p"],
                    "Paired differences between algorithms (same seeds) with exact sign-flip p-values.", "tab:paired-exact"),
           to_latex(cost, ["env", "algo", "n_runs", "runtime_total_s_mean", "train_s_per_1k_steps", "inference_ms_per_action", "n_parameters", "runtime_relative_to_dqn"],
                    "Computational cost (wall-clock on the machine that ran the experiments).", "tab:cost"),
           to_latex(bw, ["env", "algo", "metric", "n_seeds", "best_seed", "best_value", "worst_seed", "worst_value"], "Best and worst seed.", "tab:best-worst")]
    (out / "tables.tex").write_text("\n".join(tex), encoding="utf-8")

    def md(rows, cols):
        if not rows:
            return "_no data_\n"
        f = lambda v: "—" if v is None or v == "" else (f"{v:.4g}" if isinstance(v, float) else str(v))  # noqa: E731
        return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols), *["| " + " | ".join(f(r.get(c)) for c in cols) + " |" for r in rows]]) + "\n"

    banner = provenance_banner(records, a.expect_runs)
    extra = ["", "## Additional analysis for the final report", "",
             "### Best and worst seed (last checkpoint)", "", md(bw, ["env", "algo", "metric", "n_seeds", "best_seed", "best_value", "worst_seed", "worst_value", "range"]),
             "### Exact paired tests on final mean return", "",
             "Exact sign-flip permutation test over the paired seeds. **With 5 seeds the smallest attainable two-sided p-value is 0.0625, so a p < 0.05 is impossible by construction**; "
             "use the paired differences, win counts and bootstrap CIs descriptively and do not claim significance from five seeds.", "",
             md(pw_exact, ["env", "a", "b", "n_pairs", "mean_diff_a_minus_b", "wins_a", "wins_b", "p_exact_two_sided", "min_attainable_p", "can_reach_p_lt_0_05"]),
             "### Paired differences in success rate", "", md(pw_succ, ["env", "a", "b", "n_pairs", "mean_diff_a_minus_b", "ci_low", "ci_high", "ci_excludes_zero", "low_n_warning"]),
             "### Computational cost", "", "Wall-clock times depend on the machine; HQDQN includes classical circuit simulation (no quantum-hardware claim).", "",
             md(cost, ["env", "algo", "n_runs", "runtime_total_s_mean", "train_s_per_1k_steps", "inference_ms_per_action", "n_parameters", "runtime_relative_to_dqn"]),
             "### Cross-environment ranks (descriptive only)", "", md(ranks, ["env", "algo", "rank", "of", "return_mean", "success_mean", "n_seeds"])]
    rp = out / "report.md"
    text = rp.read_text(encoding="utf-8")
    head, _, rest = text.partition("\n\n")
    rp.write_text(head + "\n\n" + (banner + "\n\n" if banner else "") + rest + "\n".join(extra), encoding="utf-8")
    print(f"analysed {info['n_runs']} verified run(s), excluded {info['n_excluded']}; wrote {out}")
    if banner:
        print(banner)
    return 0


if __name__ == "__main__":
    sys.exit(main())
