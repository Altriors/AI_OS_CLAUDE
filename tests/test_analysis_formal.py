"""Tests of the formal-analysis helpers. Unit tests feed small hand-built records to the pure functions (the expected numbers are worked out by
hand in the comments); the integration test runs the real CLI on real tiny training runs. No test claims anything about algorithm quality."""
import subprocess
import sys
from pathlib import Path

import pytest

from uhqdqn.analysis.aggregate import collect_runs
from uhqdqn.analysis.formal import best_worst_seed, cost_table, exact_signflip_p, pairwise_exact, provenance_banner, rank_table, to_latex

ROOT = Path(__file__).resolve().parents[1]


def rec(env, algo, seed, ret, succ=0.0, kind="formal", rt=100.0, steps=1000):
    blk = {"mean_return": ret, "success_rate": succ, "mean_length": 10.0, "std_return": 1.0, "returns": [ret]}
    return {"env": env, "algo": algo, "seed": seed, "kind": kind, "last": blk, "best": blk, "runtime_total_s": rt, "runtime_train_s": rt * 0.9,
            "env_steps": steps, "inference_ms": 0.1, "n_parameters": 1000}


def test_exact_signflip_p_values_and_the_five_seed_floor():
    assert exact_signflip_p([1, 2, 3, 4, 5]) == 2 / 32                  # only the all-plus and all-minus patterns reach the observed |mean|
    assert exact_signflip_p([-3, -1, -2, -5, -4]) == 2 / 32
    assert exact_signflip_p([1, -1]) == 1.0                              # observed mean 0: every sign pattern is at least as extreme
    assert exact_signflip_p([]) is None and exact_signflip_p([1.0] * 21) is None
    assert exact_signflip_p([1] * 10) == 2 / 1024
    assert 2 / 2 ** 5 > 0.05 and 2 / 2 ** 6 < 0.05                       # five seeds can never reach p < 0.05; six can


def test_pairwise_exact_counts_wins_and_flags_the_floor():
    recs = [rec("cartpole", "dqn", s, 100 + s) for s in range(5)] + [rec("cartpole", "rainbow", s, 200 + 2 * s) for s in range(5)]
    (row,) = pairwise_exact(recs)
    assert (row["a"], row["b"], row["n_pairs"]) == ("dqn", "rainbow", 5)
    assert row["wins_b"] == 5 and row["wins_a"] == 0 and row["p_exact_two_sided"] == 2 / 32
    assert row["min_attainable_p"] == 2 / 32 and row["can_reach_p_lt_0_05"] is False
    assert row["mean_diff_a_minus_b"] == pytest.approx(sum((100 + s) - (200 + 2 * s) for s in range(5)) / 5)


def test_best_worst_seed_never_drops_a_seed():
    vals = {0: 10.0, 1: 50.0, 2: 30.0, 3: -5.0, 4: 20.0}
    (row,) = best_worst_seed([rec("maze_v2", "dqn", s, v) for s, v in vals.items()])
    assert (row["best_seed"], row["best_value"], row["worst_seed"], row["worst_value"], row["n_seeds"]) == (1, 50.0, 3, -5.0, 5)
    assert row["range"] == 55.0 and row["per_seed"] == "0:10 1:50 2:30 3:-5 4:20"


def test_rank_table_means_only_over_environments_where_every_algorithm_ran():
    algos = ["dqn", "double_dqn", "hqdqn", "rainbow"]
    recs = []
    for env in ("cartpole", "maze_v2"):                                   # complete: all four algorithms
        for i, a in enumerate(algos):
            recs.append(rec(env, a, 0, 100.0 * (i + 1)))                  # rainbow best, dqn worst
    recs += [rec("mountaincar", "dqn", 0, 1.0), rec("mountaincar", "rainbow", 0, 2.0)]   # incomplete environment
    rows = rank_table(recs)
    mean = {r["algo"]: r["rank"] for r in rows if str(r["env"]).startswith("MEAN RANK")}
    assert mean == {"dqn": 4.0, "double_dqn": 3.0, "hqdqn": 2.0, "rainbow": 1.0}
    assert "2 complete" in next(r["env"] for r in rows if str(r["env"]).startswith("MEAN RANK"))


def test_cost_table_relative_to_dqn_and_missing_values_stay_missing():
    recs = [rec("cartpole", "dqn", 0, 1, rt=10.0), rec("cartpole", "hqdqn", 0, 1, rt=150.0)]
    rows = {r["algo"]: r for r in cost_table(recs)}
    assert rows["hqdqn"]["runtime_relative_to_dqn"] == pytest.approx(15.0) and rows["dqn"]["runtime_relative_to_dqn"] == pytest.approx(1.0)
    no_base = {r["algo"]: r for r in cost_table([rec("lunarlander", "hqdqn", 0, 1)])}
    assert no_base["hqdqn"]["runtime_relative_to_dqn"] is None           # no DQN reference: reported as missing, not invented


def test_provenance_banner_blocks_pilot_and_partial_data_from_being_read_as_final():
    pilot = [rec("cartpole", "dqn", s, 1, kind="pilot") for s in range(3)]
    assert "NOT FINAL EVIDENCE" in provenance_banner(pilot, None)
    formal_partial = [rec("cartpole", "dqn", s, 1) for s in range(3)]
    b = provenance_banner(formal_partial, 80)
    assert "INCOMPLETE: 3 of 80" in b and "NOT FINAL" not in b
    assert provenance_banner([rec("cartpole", "dqn", 0, 1)] * 80, 80).startswith("> Complete")
    mixed = pilot + [rec("cartpole", "dqn", 9, 1)]
    assert "NOT FINAL EVIDENCE" in provenance_banner(mixed, None)


def test_latex_escapes_and_writes_missing_values_as_dashes_never_zero():
    t = to_latex([{"env": "maze_v2", "x": None, "y": 1.23456, "z": float("nan"), "ok": True}], ["env", "x", "y", "z", "ok"], "cap", "tab:t")
    assert "maze\\_v2 & -- & 1.23 & -- & yes" in t and "\\toprule" in t and "\\label{tab:t}" in t and " 0 " not in t


def test_cli_end_to_end_on_real_tiny_runs(tmp_path):
    out = tmp_path / "outputs"
    spec = tmp_path / "mini.yaml"
    spec.write_text("experiment:\n  kind: pilot\n  name: mini_af\n  seeds: [9401, 9402]\n  environments: [cartpole]\n  algorithms: [dqn, double_dqn]\n"
                    "overrides:\n  train: {total_steps: 500, eval_interval: 250, log_interval: 100, checkpoint_interval: 250}\n"
                    "  evaluation: {episodes: 2, final_episodes: 2}\n  agent: {learning_starts: 100}\n")
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_experiments.py"), "--spec", str(spec), "--output-root", str(out)], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-400:] + r.stderr[-400:]
    res = tmp_path / "analysis"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "analyze_formal.py"), "--root", str(out), "--out", str(res), "--expect-runs", "4"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-400:] + r.stderr[-400:]
    for f in ("report.md", "best_worst_seed.csv", "pairwise_exact_tests.csv", "pairwise_success_rate.csv", "computational_cost.csv", "environment_ranks.csv", "tables.tex", "summary_last.csv"):
        assert (res / f).exists(), f
    text = (res / "report.md").read_text()
    assert "NOT FINAL EVIDENCE" in text and "Best and worst seed" in text and "p < 0.05 is impossible" in text
    records, excluded = collect_runs(out)
    assert len(records) == 4 and excluded == []
    # the analysis only reads: the run directories are byte-identical afterwards
    assert not list(out.rglob("analysis*"))
