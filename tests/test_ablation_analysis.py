import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from uhqdqn.analysis.ablation import IMPROVEMENTS, improvement_effects, scaling_table
from uhqdqn.analysis.aggregate import collect_runs, pairwise, summarize
from uhqdqn.analysis.derived import derived_from_eval
from uhqdqn.analysis.report import generate_report
from uhqdqn.config import CONFIG_DIR, ConfigError, build_config, is_canonical, reserved_formal_seeds, run_dir_for
from uhqdqn.training import Trainer
from helpers import tiny_cfg

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from run_experiments import plan_runs  # noqa: E402


def _ev(steps, rets, sucs):
    return [{"global_step": str(s), "mean_return": str(r), "success_rate": str(c)} for s, r, c in zip(steps, rets, sucs)]


def test_derived_metrics_hand_computed():
    d = derived_from_eval(_ev([0, 100, 200, 300, 400], [10, 50, 100, 100, 100], [0, 0.2, 0.6, 1.0, 1.0]))
    assert d["steps_to_success"] == 200.0
    assert d["auc_mean_return"] == pytest.approx((30 + 75 + 100 + 100) * 100 / 400)
    assert d["final_window_mean"] == pytest.approx(100.0) and d["final_window_std"] == pytest.approx(0.0)
    assert d["steps_to_90pct_plateau"] == 200.0  # 10 + 0.9*(100-10) = 91 -> first reached at 200


def test_derived_metrics_undefined_cases_are_none_not_zero():
    d = derived_from_eval(_ev([0, 100, 200], [-200, -200, -200], [0, 0, 0]))
    assert d["steps_to_success"] is None and d["steps_to_90pct_plateau"] is None
    assert derived_from_eval([])["auc_mean_return"] is None


def _rec(env, label, seed, ret, suc=0.0):
    return {"env": env, "algo": label, "algo_base": label, "seed": seed, "last": {"mean_return": ret, "success_rate": suc, "mean_length": 1.0},
            "best": None, "runtime_train_s": 1.0, "runtime_total_s": 1.0, "n_parameters": 1, "env_steps": 1, "run_dir": ""}


def test_improvement_effects_difference_in_differences():
    recs = []
    for seed, vals in enumerate([(100, 110, 50, 80), (120, 125, 60, 85), (90, 95, 40, 75)]):
        for lab, val in zip(IMPROVEMENTS["double"], vals):
            recs.append(_rec("cartpole", lab, seed, val))
    (row,) = [r for r in improvement_effects(recs) if r["improvement"] == "double"]
    assert row["n_seeds"] == 3 and row["low_n_warning"]
    assert row["effect_classical"] == pytest.approx(np.mean([10, 5, 5])) and row["effect_hybrid"] == pytest.approx(np.mean([30, 25, 35]))
    assert row["did"] == pytest.approx(np.mean([20, 20, 30])) and row["did_ci_low"] <= row["did"] <= row["did_ci_high"]


def test_effects_use_only_seeds_present_in_all_four_runs():
    recs = []
    for lab in IMPROVEMENTS["dueling"]:
        recs += [_rec("maze_v2", lab, s, 1.0 if "dueling" in lab else 0.0) for s in (0, 1)]
    recs.append(_rec("maze_v2", "dueling_dqn", 2, 9.9))
    (row,) = [r for r in improvement_effects(recs) if r["improvement"] == "dueling"]
    assert row["n_seeds"] == 2 and row["did"] == pytest.approx(0.0)
    assert improvement_effects([_rec("maze_v2", "dqn", 0, 1.0)]) == []


def test_pairwise_and_scaling_tables():
    recs = [_rec("cartpole", l, s, v, suc) for l, v, suc in (("dqn", 10.0, 0.1), ("hqdqn", 14.0, 0.5)) for s in (0, 1)]
    (row,) = pairwise(recs, labels=["dqn", "hqdqn"], metric="success_rate")
    assert row["n_pairs"] == 2 and row["mean_diff_a_minus_b"] == pytest.approx(-0.4)
    recs = []
    for q, l, ret in ((4, 2, 1.0), (6, 2, 2.0), (4, 1, 3.0), (4, 4, 4.0)):
        for s in (0, 1):
            r = _rec("cartpole", f"hqdqn_{q}_{l}", s, ret)
            r.update(algo_base="hqdqn", n_qubits=q, n_layers=l, n_quantum_parameters=q * l * 3)
            recs.append(r)
    assert {(r["n_qubits"], r["return_mean"]) for r in scaling_table(recs, "n_qubits")} == {(4, 1.0), (6, 2.0)}
    assert {(r["n_layers"], r["return_mean"]) for r in scaling_table(recs, "n_layers")} == {(1, 3.0), (2, 1.0), (4, 4.0)}


SPECS = [CONFIG_DIR / "planned" / "experiments" / n for n in ("pilot_ablation.yaml", "formal_ablation.yaml")]


@pytest.mark.planned
@pytest.mark.parametrize("spec_path", SPECS)
def test_ablation_specs_are_valid_and_cover_the_required_study(spec_path):
    spec = yaml.safe_load(open(spec_path))
    arms = {a["name"]: a for a in spec["arms"]}
    assert len(arms) == len(spec["arms"]) and spec["experiment"]["environments"] == ["cartpole", "maze_v2"]
    required = {"dqn", "double_dqn", "hqdqn", "double_hqdqn", "dueling_hqdqn", "per_hqdqn", "nstep_hqdqn", "combined_hqdqn", "rainbow",
                "classical_bottleneck_dqn", "frozen_hqdqn", "hqdqn_q6", "hqdqn_q8", "hqdqn_L1", "hqdqn_L4", "rainbow_matched"}
    assert required <= set(arms)
    for tier, names in spec["experiment"]["tiers"].items():
        assert set(names) <= set(arms), tier
    kind = spec["experiment"]["kind"]
    for env in spec["experiment"]["environments"]:
        for arm in arms.values():
            cfg = build_config(arm["algo"], env, seed=spec["experiment"]["seeds"][0], kind=kind, name=spec["experiment"]["name"],
                               spec_overrides={**(spec.get("overrides") or {}), "experiment": {"arm": arm["name"]}},
                               set_overrides=list(arm.get("set", [])) + list((arm.get("per_env") or {}).get(env, [])))
            assert cfg.experiment.arm == arm["name"] and is_canonical(cfg)


@pytest.mark.planned
def test_pilot_and_formal_ablations_are_separated():
    pilot, formal = (yaml.safe_load(open(p))["experiment"] for p in SPECS)
    assert pilot["kind"] == "pilot" and formal["kind"] == "formal" and pilot["name"] != formal["name"]
    assert not set(pilot["seeds"]) & set(reserved_formal_seeds()) and set(formal["seeds"]) <= set(reserved_formal_seeds())


@pytest.mark.planned
def test_plan_runs_tiers_filters_and_per_env_overrides():
    spec = yaml.safe_load(open(SPECS[0]))
    plan = plan_runs(spec, ["cartpole", "maze_v2"], [1000], None, None, "scaling")
    assert [a["name"] for e, s, a in plan if e == "cartpole"] == spec["experiment"]["tiers"]["scaling"]
    rm = {e: a["set"] for e, s, a in plan_runs(spec, ["cartpole", "maze_v2"], [1000], None, ["rainbow_matched"], "full")}
    assert rm == {"cartpole": ["agent.hidden_sizes=[35,35]"], "maze_v2": ["agent.hidden_sizes=[27,27]"]}
    with pytest.raises(ConfigError):
        plan_runs(spec, ["cartpole"], [1000], None, None, "nope")
    legacy = yaml.safe_load(open(CONFIG_DIR / "experiments" / "pilot.yaml"))
    assert len(plan_runs(legacy, ["cartpole"], [1000, 1001], None, None, None)) == 8


@pytest.mark.planned
def test_formal_ablation_cli_refuses_without_authorization(tmp_path):
    r = subprocess.run([sys.executable, str(Path(__file__).parents[1] / "scripts" / "run_experiments.py"), "--spec", str(SPECS[1]),
                        "--tier", "scaling", "--output-root", str(tmp_path)], capture_output=True, text=True)
    assert r.returncode == 2 and "authorization" in r.stderr and not (tmp_path / "formal").exists()


def test_rainbow_matched_widths_match_dqn_parameter_count():
    from uhqdqn.envs import env_dims, make_env
    from uhqdqn.models import build_model
    for env, hidden in (("cartpole", "[35,35]"), ("maze_v2", "[27,27]")):
        counts = {}
        for algo, sets in (("dqn", []), ("rainbow", ["agent.noisy=true", "agent.epsilon_start=0.0", "agent.epsilon_end=0.0", f"agent.hidden_sizes={hidden}"])):  # NoisyNet-only widths (planned arm)
            cfg = build_config(algo, env, set_overrides=sets)
            od, na = env_dims(make_env(cfg.env))
            counts[algo] = sum(p.numel() for p in build_model(cfg, od, na).parameters())
        assert abs(counts["rainbow"] / counts["dqn"] - 1) < 0.01, (env, counts)


@pytest.mark.planned
def test_real_runs_through_arms_to_effect_tables_and_report(tmp_path):
    names = [("dqn", "dqn"), ("double_dqn", "double_dqn"), ("hqdqn", "hqdqn"), ("double_hqdqn", "double_hqdqn")]
    for seed in (1000, 1001):
        for name, algo in names:
            cfg = tiny_cfg(algo, "cartpole", output_root=tmp_path / "ab", seed=seed, experiment__arm=name)
            Trainer(cfg, verbose=False).run()
            assert run_dir_for(cfg).parent.name == name  # arm is the run-dir component
    recs, excl = collect_runs(tmp_path / "ab")
    assert len(recs) == 8 and not excl
    hq = next(r for r in recs if r["algo"] == "hqdqn")
    assert hq["n_quantum_parameters"] == 24 and hq["n_qubits"] == 4 and hq["n_layers"] == 2 and hq["inference_ms"] > 0
    assert {r["algo"] for r in summarize(recs)} == {n for n, _ in names}
    assert len(improvement_effects(recs, "mean_return")) == 1
    generate_report([tmp_path / "ab"], tmp_path / "out")
    txt = (tmp_path / "out" / "report.md").read_text()
    assert "Do classical improvements transfer" in txt and (tmp_path / "out" / "improvement_effects.png").exists()
    assert "completed & verified runs: **8**" in txt


def test_arm_name_is_validated():
    with pytest.raises(ConfigError):
        build_config("dqn", "cartpole", spec_overrides={"experiment": {"arm": "bad name/../x"}})
