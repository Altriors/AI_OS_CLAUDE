"""Scope guard: exactly FOUR active algorithms x FOUR environments = 16 primary combinations; 11 planned design records
that are rejected everywhere. These tests do not enable the planned-variant developer switch."""
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from uhqdqn.config import ACTIVE_ALGOS, ALL_ALGOS, ALGOS, ENV_SLUGS, ConfigError, build_config, config_hash, load_yaml
from uhqdqn.demo.contract import ContractApi
from uhqdqn.demo.registry import DemoError, make_untrained
from uhqdqn.demo.training_manager import config_fields
from uhqdqn.variants import PLANNED_ALGOS, VARIANTS, available_algos, planned_enabled

ROOT = Path(__file__).resolve().parents[1]
FOUR = ("dqn", "double_dqn", "hqdqn", "rainbow")


def test_exactly_four_active_eleven_planned_fifteen_total():
    assert set(ACTIVE_ALGOS) == set(FOUR) and len(ACTIVE_ALGOS) == 4 and set(ALGOS) == set(FOUR)
    assert len(PLANNED_ALGOS) == 11 and len(ALL_ALGOS) == 15 and not set(PLANNED_ALGOS) & set(ACTIVE_ALGOS)
    assert all(VARIANTS[a].status == "active" for a in ACTIVE_ALGOS) and all(VARIANTS[a].status == "planned" for a in PLANNED_ALGOS)
    assert not planned_enabled() and available_algos() == ACTIVE_ALGOS


@pytest.mark.parametrize("algo", PLANNED_ALGOS)
def test_planned_algorithms_are_rejected_with_a_clear_error(algo):
    with pytest.raises(ConfigError, match="PLANNED"):
        build_config(algo, "cartpole")
    with pytest.raises(DemoError):
        make_untrained(algo, "cartpole")
    with pytest.raises(DemoError):
        config_fields(algo, "cartpole")


def test_planned_yamls_exist_and_parse_and_active_yamls_are_not_mixed_up():
    for a in PLANNED_ALGOS:
        f = ROOT / "configs" / "planned" / "algos" / f"{a}.yaml"
        assert f.exists() and isinstance(load_yaml(f), dict), a
        assert not (ROOT / "configs" / "algos" / f"{a}.yaml").exists(), a
    for a in ACTIVE_ALGOS:
        assert (ROOT / "configs" / "algos" / f"{a}.yaml").exists(), a
    for n in ("pilot_ablation.yaml", "formal_ablation.yaml"):
        assert yaml.safe_load(open(ROOT / "configs" / "planned" / "experiments" / n)) and not (ROOT / "configs" / "experiments" / n).exists()


def test_train_cli_rejects_a_planned_algorithm_with_exit_2(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "train.py"), "--algo", "double_hqdqn", "--env", "cartpole", "--output-root", str(tmp_path)],
                       capture_output=True, text=True)
    assert r.returncode == 2, r.stdout[-300:] + r.stderr[-300:]


def test_api_serves_exactly_the_four_active_algorithms(demo_root):
    items = ContractApi(demo_root).algorithms()
    assert sorted(i["id"] for i in items) == sorted(FOUR) and all(i["core"] for i in items)
    assert [i["id"] for i in items if i["hybrid"]] == ["hqdqn"]


def test_ui_registry_has_four_rendered_algorithms_and_planned_blurbs_are_separate():
    src = (ROOT / "dashboard" / "src" / "config" / "registry.ts").read_text()
    block = lambda name: re.search(rf"export const {name}[^=]*= \{{\n(.*?)\n\}};", src, re.S).group(1)
    keys = lambda b: re.findall(r"^\s{2}(\w+):", b, re.M)
    assert sorted(keys(block("ALGORITHMS"))) == sorted(FOUR)
    assert sorted(keys(block("PLANNED_ALGORITHMS"))) == sorted(PLANNED_ALGOS)
    assert "HYBRID_ALGO_IDS: AlgoId[] = ['hqdqn']" in src
    types = (ROOT / "dashboard" / "src" / "api" / "types.ts").read_text()
    assert sorted(re.findall(r"'(\w+)'", re.search(r"export type AlgoId = ([^;]+);", types).group(1))) == sorted(FOUR)


def test_primary_plan_is_four_algorithms_times_four_environments():
    from run_experiments import plan_runs  # scripts/ is put on the path by the conftest below
    spec = load_yaml(ROOT / "configs" / "experiments" / "pilot.yaml")
    plan = plan_runs(spec, list(ENV_SLUGS), [1000], None, None, None)
    assert len(plan) == 16 and {(e, a["algo"]) for e, s, a in plan} == {(e, a) for e in ENV_SLUGS for a in FOUR}
    formal = load_yaml(ROOT / "configs" / "experiments" / "formal.yaml")
    assert len(plan_runs(formal, list(ENV_SLUGS), [0, 1, 2, 3, 4], None, None, None)) == 80


def test_v1_config_hashes_are_unchanged():
    frozen = json.load(open(Path(__file__).parent / "frozen_config_hashes_v1.json"))
    assert len(frozen) == 16 and {k.split("/")[0] for k in frozen} == set(FOUR)
    for key, h in frozen.items():
        algo, env = key.split("/")
        assert config_hash(build_config(algo, env, set_overrides=["agent.noisy=true", "agent.epsilon_start=0.0", "agent.epsilon_end=0.0"] if algo == "rainbow" else None)) == h, key  # historical Rainbow = NoisyNet-only
