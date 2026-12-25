"""Canonical Rainbow explores epsilon-greedy; the ORIGINAL NoisyNet-only Rainbow is an ablation that must reproduce the historical config hashes."""
import json
from pathlib import Path

import numpy as np
import pytest

from helpers import fill_buffer, make_agent
from uhqdqn.config import ConfigError, build_config, config_hash, is_canonical

NOISYNET = ["agent.noisy=true", "agent.epsilon_start=0.0", "agent.epsilon_end=0.0"]
ENVS = ("cartpole", "lunarlander", "maze_v2", "mountaincar")


def test_canonical_rainbow_is_epsilon_greedy_with_every_other_component():
    cfg = build_config("rainbow", "maze_v2", seed=0, kind="formal", name="t")
    a = cfg.agent
    assert not a.noisy and a.epsilon_start == 1.0 and a.epsilon_end == 0.05 and is_canonical(cfg)
    assert a.double and a.dueling and a.prioritized and a.distributional and a.n_step == 3


@pytest.mark.parametrize("env", ENVS)
def test_noisynet_ablation_reproduces_the_historical_config_hash(env):
    frozen = json.load(open(Path(__file__).parent / "frozen_config_hashes_v1.json"))
    assert config_hash(build_config("rainbow", env, set_overrides=NOISYNET)) == frozen[f"rainbow/{env}"]


@pytest.mark.parametrize("env", ENVS)
def test_canonical_rainbow_hash_differs_from_the_historical_one_and_is_frozen(env):
    frozen_v1 = json.load(open(Path(__file__).parent / "frozen_config_hashes_v1.json"))
    frozen_v2 = json.load(open(Path(__file__).parent / "frozen_config_hashes_rainbow_epsilon_v2.json"))
    h = config_hash(build_config("rainbow", env))
    assert h != frozen_v1[f"rainbow/{env}"] and h == frozen_v2[f"rainbow/{env}"]


def test_noisynet_rainbow_is_not_canonical_and_formal_rejects_it():
    cfg = build_config("rainbow", "maze_v2", seed=0, kind="pilot", name="ablation_rainbow_noisynet_v1", set_overrides=NOISYNET)
    assert cfg.agent.noisy and not is_canonical(cfg)
    with pytest.raises(ConfigError):
        build_config("rainbow", "maze_v2", seed=0, kind="formal", name="t", set_overrides=NOISYNET)


def test_invalid_exploration_mixes_are_rejected():
    with pytest.raises(ConfigError):
        build_config("rainbow", "maze_v2", set_overrides=["agent.noisy=true"])  # noisy with epsilon > 0
    with pytest.raises(ConfigError):
        build_config("rainbow", "maze_v2", set_overrides=["agent.epsilon_start=0.0", "agent.epsilon_end=0.0"])  # epsilon-greedy with epsilon 0


def test_other_algorithms_cannot_be_noisy():
    with pytest.raises(ConfigError):
        build_config("dqn", "maze_v2", set_overrides=["agent.noisy=true"])


def test_epsilon_rainbow_uses_plain_layers_noisynet_uses_noisy_layers():
    _, eps, _ = make_agent("rainbow")
    _, noisy, _ = make_agent("rainbow", agent__noisy=True, agent__epsilon_start=0.0, agent__epsilon_end=0.0)
    kinds = lambda ag: {type(m).__name__ for m in ag.online.modules()}
    assert "NoisyLinear" not in kinds(eps) and "NoisyLinear" in kinds(noisy)
    fill_buffer(eps, 64)
    assert 0 <= eps.select_action(np.zeros(4, np.float32)) < eps.n_actions


def test_ablation_may_use_formal_seeds_but_other_non_formal_runs_may_not():
    from uhqdqn.training import AuthorizationError, check_authorization
    ok = build_config("rainbow", "maze_v2", seed=0, kind="pilot", name="ablation_rainbow_noisynet_v1", set_overrides=NOISYNET)
    check_authorization(ok, authorize_formal=False)  # allowed: own output tree, pairs with the formal seeds
    assert "outputs/pilot/ablation_rainbow_noisynet_v1" in str(__import__("uhqdqn.config", fromlist=["run_dir_for"]).run_dir_for(ok)).replace("\\", "/")
    for kind, name in (("pilot", "pilot_v1"), ("pilot", "some_other_experiment"), ("dev", "dev")):
        bad = build_config("rainbow", "maze_v2", seed=0, kind=kind, name=name, set_overrides=NOISYNET)
        with pytest.raises(AuthorizationError):
            check_authorization(bad, authorize_formal=False)


def test_ablation_spec_uses_formal_seeds_all_four_envs_and_is_not_formal():
    import yaml
    from uhqdqn.config import CONFIG_DIR
    ex = yaml.safe_load(open(CONFIG_DIR / "experiments" / "ablation_rainbow_noisynet.yaml"))["experiment"]
    assert ex["seeds"] == [0, 1, 2, 3, 4] and sorted(ex["environments"]) == sorted(ENVS) and ex["kind"] == "pilot" and ex["name"].startswith("ablation_")
