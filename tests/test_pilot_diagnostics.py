"""Tests of analysis/pilot.py and scripts/pilot_diagnostics.py. Unit tests use small hand-built series whose expected values are worked out in the
comments; the integration test runs the real CLI on real tiny training runs; the last block asserts the MEASURED pilot findings and runs only
when the pilot archive is present (outputs/pilot/pilot_v1), otherwise it is skipped with a reason."""
import subprocess
import sys
from pathlib import Path

import pytest

from uhqdqn.analysis.pilot import (concurrency, formal_extrapolation, group_summary, learner_stats, ratios_within_env, run_dirs, run_metrics, stability,
                                   training_episodes)
from uhqdqn.demo.monitor import read_csv_safe

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "outputs" / "pilot" / "pilot_v1"


def ev(*means, std=1.0, n=5):
    return [{"global_step": str(4000 * i), "mean_return": str(m), "std_return": str(std), "n_episodes": str(n)} for i, m in enumerate(means)]


def test_stability_peak_drawdown_and_noise_scale():
    s = stability(ev(10, 300, 100, 250, 40, 30), final_last=20.0)
    assert s["peak"] == 300 and s["peak_step"] == 4000 and s["periodic_final"] == 30 and s["drawdown"] == 270   # 300 - 30
    assert s["final_minus_periodic_final"] == -10.0 and s["n_evals"] == 6 and s["peak_n_episodes"] == 5
    assert s["std_last3"] == pytest.approx(((250 - 106.6667) ** 2 + (40 - 106.6667) ** 2 + (30 - 106.6667) ** 2) ** 0.5 / 3 ** 0.5, rel=1e-4)  # population std of [250, 40, 30]
    assert s["mean_abs_change"] == pytest.approx((290 + 200 + 150 + 210 + 10) / 5)
    mono = stability(ev(10, 20, 30, 40), None)
    assert mono["drawdown"] == 0 and mono["final_minus_periodic_final"] is None   # a monotone curve has no drawdown; a missing final is not invented
    assert stability([], 1.0) == {}


def test_learner_statistics_ignore_blank_values():
    rows = [{"loss": "1.0", "grad_norm": "2.0", "mean_q": "5", "steps_per_s": "100"}, {"loss": "", "grad_norm": "4.0", "mean_q": "-7", "steps_per_s": ""},
            {"loss": "3.0", "grad_norm": "nan", "mean_q": "6", "steps_per_s": "300"}]
    s = learner_stats(rows)
    assert s["loss_median"] == 2.0 and s["loss_max"] == 3.0 and s["grad_norm_median"] == 3.0 and s["grad_norm_max"] == 4.0   # blank/NaN skipped, never 0
    assert (s["mean_q_first"], s["mean_q_last"], s["mean_q_maxabs"]) == (5.0, 6.0, 7.0) and s["steps_per_s_median"] == 200.0


def test_gradient_windows_above_the_clip_threshold_are_counted():
    rows = [{"grad_norm": g} for g in ("2.0", "10.0", "10.5", "", "25.0", "nan")]
    s = learner_stats(rows, clip=10.0)
    assert s["grad_windows"] == 4 and s["grad_windows_above_clip"] == 2 and s["grad_clip_norm"] == 10.0   # strictly above; blanks/NaN are not windows
    assert learner_stats(rows)["grad_windows_above_clip"] is None                                            # unknown threshold: not guessed


def test_training_episode_goal_counting():
    rows = [{"episode": str(i), "global_step": str(200 * (i + 1)), "return": str(r), "success": str(int(r > -200)), "epsilon": "0.8"} for i, r in enumerate([-200] * 7 + [-151, -200, -200])]
    t = training_episodes(rows)
    assert t["n_episodes"] == 10 and t["goal_episodes"] == 1 and t["first_goal_step"] == 1600 and t["return_max"] == -151 and t["epsilon_last"] == 0.8
    assert t["return_mean_first20pct"] == -200 and training_episodes([]) == {}


def test_concurrency_detects_sequential_and_overlapping_runs():
    mk = lambda a, b: {"created_at": a, "finished_at": b, "runtime_total_s": 60}  # noqa: E731
    seq = [mk("2026-01-01T10:00:00", "2026-01-01T10:10:00"), mk("2026-01-01T10:10:00", "2026-01-01T10:20:00"), mk("2026-01-01T10:30:00", "2026-01-01T10:40:00")]
    c = concurrency(seq)
    assert c["peak_simultaneous_runs"] == 1 and c["overlapping_pairs"] == 0 and c["wall_span_h"] == pytest.approx(40 / 60)
    par = seq[:1] + [mk("2026-01-01T10:05:00", "2026-01-01T10:15:00")]
    assert concurrency(par)["peak_simultaneous_runs"] == 2 and concurrency(par)["overlapping_pairs"] == 1
    assert concurrency([{"created_at": None, "finished_at": None, "runtime_total_s": 1}])["n_with_timestamps"] == 0


def _m(env, algo, seed, ms_step, ms_upd, **kw):
    d = {"env": env, "algo": algo, "seed": seed, "final_mean": 1.0, "ms_per_env_step": ms_step, "ms_per_update": ms_upd}
    d.update(kw)
    return d


def test_formal_extrapolation_measured_versus_fast_scenario():
    S = group_summary([_m("cartpole", "dqn", 0, 5.0, 6.0), _m("cartpole", "dqn", 1, 5.0, 4.0),     # mean 5 ms/update
                       _m("lunarlander", "dqn", 0, 2.0, 2.0), _m("lunarlander", "dqn", 1, 2.0, 2.0)])  # mean 2 ms/update = the fastest
    X = formal_extrapolation(S, {"cartpole": 1000, "lunarlander": 3600}, n_seeds=5)
    cart = next(r for r in X["rows"] if r["env"] == "cartpole")
    assert cart["hours_measured"] == pytest.approx(5.0 / 1000 * 1000 * 5 / 3600) and cart["hours_fast"] == pytest.approx(2.0 / 1000 * 1000 * 5 / 3600)
    assert X["total_hours_fast"] < X["total_hours_measured"]                       # the unloaded-speed scenario is never slower than the measured one
    lunar = next(r for r in X["rows"] if r["env"] == "lunarlander")
    assert lunar["hours_measured"] == lunar["hours_fast"] == pytest.approx(2.0 / 1000 * 3600 * 5 / 3600)
    R = {(r["env"], r["algo"]): r for r in ratios_within_env(group_summary([_m("e", "dqn", 0, 2.0, 1.0), _m("e", "hqdqn", 0, 40.0, 1.0)]))}
    assert R[("e", "hqdqn")]["relative_to_dqn"] == pytest.approx(20.0) and R[("e", "dqn")]["relative_to_dqn"] == 1.0


def test_windows_written_csv_with_crlf_line_endings_is_read(tmp_path):
    f = tmp_path / "eval.csv"
    f.write_bytes(b"global_step,n_episodes,mean_return,std_return\r\n0,5,9.5,1.0\r\n4000,5,300.0,2.0\r\n")
    rows = read_csv_safe(f)
    assert [r["mean_return"] for r in rows] == ["9.5", "300.0"] and stability(rows, None)["peak"] == 300.0


def test_cli_end_to_end_on_real_tiny_runs(tmp_path):
    out, spec = tmp_path / "outputs", tmp_path / "mini.yaml"
    spec.write_text("experiment:\n  kind: pilot\n  name: mini_pd\n  seeds: [9501, 9502]\n  environments: [cartpole]\n  algorithms: [dqn, double_dqn]\n"
                    "overrides:\n  train: {total_steps: 500, eval_interval: 250, log_interval: 100, checkpoint_interval: 250}\n  evaluation: {episodes: 2, final_episodes: 2}\n  agent: {learning_starts: 100}\n")
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_experiments.py"), "--spec", str(spec), "--output-root", str(out)], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-300:] + r.stderr[-300:]
    root = out / "pilot" / "mini_pd"
    res = tmp_path / "diag"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "pilot_diagnostics.py"), "--root", str(root), "--spec", str(spec), "--out", str(res)], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-400:] + r.stderr[-400:]
    text = (res / "diagnostics.md").read_text(encoding="utf-8")
    assert "run directories found: **4**" in text and "missing: **0**" in text and "Recorded file hashes verified: **4/4**" in text
    assert "peak simultaneous runs: 1" in text and "PILOT DATA" in text and "Not evidence" in text
    for f in ("pilot_run_metrics.csv", "pilot_group_summary.csv", "pilot_runtime_ratios.csv", "pilot_formal_extrapolation.csv"):
        assert (res / f).exists(), f
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "pilot_diagnostics.py"), "--root", str(root), "--spec", str(spec), "--out", str(res), "--with-q", "--no-verify"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-400:] + r.stderr[-400:]
    assert "Action-value structure of the final checkpoint" in (res / "diagnostics.md").read_text(encoding="utf-8")
    from uhqdqn.analysis.pilot import action_gap_stats
    g = action_gap_stats(run_dirs(root)[0], n_states=40)
    assert g["q_states"] == 40 and g["mean_abs_q"] > 0 and g["mean_action_gap"] >= 0 and g["relative_action_gap"] is not None
    m = run_metrics(run_dirs(root)[0])
    assert m["status"] == "completed" and m["integrity_verified"] is True and m["missing_files"] == [] and m["ms_per_update"] is not None


# ----------------------------------------------------------------------------------------------- MEASURED findings on the real pilot archive
needs_pilot = pytest.mark.skipif(not PILOT.is_dir(), reason="the pilot archive (outputs/pilot/pilot_v1) is not present on this machine")


@pytest.fixture(scope="module")
def pilot():
    M = [run_metrics(d) for d in run_dirs(PILOT)]
    return M


@needs_pilot
def test_pilot_inventory_is_complete_unique_and_verified(pilot):
    assert len(pilot) == 32 and len({(r["env"], r["algo"], r["seed"]) for r in pilot}) == 32
    assert {r["seed"] for r in pilot} == {1000, 1001} and {r["env"] for r in pilot} == {"cartpole", "lunarlander", "maze_v2", "mountaincar"}
    assert all(r["status"] == "completed" and r["integrity_verified"] is True and not r["missing_files"] and r["env_steps"] == r["budget"] == 20000 for r in pilot)


@needs_pilot
def test_pilot_mountaincar_never_saw_a_reward_signal(pilot):
    mc = [r for r in pilot if r["env"] == "mountaincar"]
    assert len(mc) == 8 and all(r["final_mean"] == -200.0 and r["final_std"] == 0.0 for r in mc)
    assert sum(r["goal_episodes"] for r in mc) == 1 and sum(r["n_episodes"] for r in mc) == 800        # one lucky episode (Rainbow seed 1000) in 800
    assert all(abs(r["epsilon_last"] - 0.81) < 1e-6 for r in mc if r["algo"] != "rainbow")           # epsilon was still 0.81 after 20,000 steps


@needs_pilot
def test_pilot_hqdqn_cartpole_peaks_then_collapses_more_than_the_classical_algorithms(pilot):
    cp = {(r["algo"], r["seed"]): r for r in pilot if r["env"] == "cartpole"}
    for seed in (1000, 1001):
        assert cp[("hqdqn", seed)]["drawdown"] > 250                                                  # measured: 306 and 356
        for other in ("dqn", "double_dqn", "rainbow"):
            assert cp[("hqdqn", seed)]["drawdown"] > cp[(other, seed)]["drawdown"]


@needs_pilot
def test_pilot_runs_executed_one_at_a_time(pilot):
    c = concurrency(pilot)
    assert c["peak_simultaneous_runs"] == 1 and c["overlapping_pairs"] == 0
