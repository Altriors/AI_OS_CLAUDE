import pytest

from uhqdqn.config import (ALGOS, ENV_SLUGS, ConfigError, build_config, config_from_dict, config_hash, is_canonical,
                           parse_override, reserved_formal_seeds, validate)
from helpers import tiny_cfg


@pytest.mark.parametrize("algo", ALGOS)
@pytest.mark.parametrize("env", list(ENV_SLUGS))
def test_all_sixteen_default_configs_load_and_are_canonical(algo, env):
    cfg = build_config(algo, env)
    assert cfg.agent.algo == algo and is_canonical(cfg)


def test_unknown_key_is_rejected_not_ignored():
    with pytest.raises(ConfigError, match="Unknown config key"):
        config_from_dict({"agent": {"learning_rat": 0.1}})
    with pytest.raises(ConfigError):
        build_config("dqn", "cartpole", set_overrides=["agent.bogus=1"])


def test_type_errors_and_yaml_float_quirk():
    with pytest.raises(ConfigError):
        config_from_dict({"agent": {"batch_size": "abc"}})
    with pytest.raises(ConfigError):
        config_from_dict({"agent": {"dueling": 1}})
    assert config_from_dict({"agent": {"lr": "1e-3"}}).agent.lr == 1e-3  # PyYAML parses 1e-3 as a string


def test_override_parsing_nested():
    assert parse_override("a.b.c=3") == {"a": {"b": {"c": 3}}}
    with pytest.raises(ConfigError):
        parse_override("novalue")


def test_algorithm_resolution():
    assert build_config("dqn", "cartpole").agent.double is False
    assert build_config("double_dqn", "cartpole").agent.double is True
    assert build_config("hqdqn", "cartpole").agent.double is False
    assert build_config("rainbow", "cartpole").agent.loss == "cross_entropy"
    assert build_config("dqn", "cartpole").agent.loss == "huber"


@pytest.mark.parametrize("bad", [["agent.double=true"], ["agent.noisy=true"], ["agent.distributional=true"], ["quantum.n_qubits=6"], ["agent.rainbow.num_atoms=11"],
                                 ["agent.per.alpha=0.3"], ["env.maze.step_penalty=-1"]])
def test_dqn_rejects_unsupported_or_unused_settings(bad):
    with pytest.raises(ConfigError):
        build_config("dqn", "cartpole", set_overrides=bad)


def test_double_dqn_cannot_disable_double():
    with pytest.raises(ConfigError):
        build_config("double_dqn", "cartpole", set_overrides=["agent.double=false"])


@pytest.mark.parametrize("flag", ["agent.dueling=false", "agent.prioritized=false", "agent.distributional=false", "agent.n_step=1"])
def test_rainbow_requires_every_component(flag):
    with pytest.raises(ConfigError):
        build_config("rainbow", "cartpole", set_overrides=[flag])


def test_epsilon_rainbow_rejects_zero_epsilon():
    with pytest.raises(ConfigError):
        build_config("rainbow", "cartpole", set_overrides=["agent.epsilon_start=0.0", "agent.epsilon_end=0.0"])


def test_hqdqn_qubit_range_dueling_and_device():
    for n in (4, 8):
        assert build_config("hqdqn", "cartpole", set_overrides=[f"quantum.n_qubits={n}"]).quantum.n_qubits == n
    for n in (3, 9):
        with pytest.raises(ConfigError):
            build_config("hqdqn", "cartpole", set_overrides=[f"quantum.n_qubits={n}"])
    # APPROVED CHANGE: dueling was previously rejected for HQDQN; it is now supported (positive coverage in test_hybrid_variants.py).
    c = build_config("hqdqn", "cartpole", set_overrides=["agent.dueling=true"])
    assert c.agent.dueling and not is_canonical(c)  # allowed, but recorded as non-canonical (use algo dueling_hqdqn for the canonical variant)
    with pytest.raises(ConfigError):
        build_config("hqdqn", "cartpole", set_overrides=["experiment.device=cuda"])


def test_formal_requires_canonical_flags():
    with pytest.raises(ConfigError):
        build_config("dqn", "cartpole", kind="formal", set_overrides=["agent.prioritized=true"])
    assert not is_canonical(build_config("dqn", "cartpole", set_overrides=["agent.prioritized=true"]))  # allowed outside formal


def test_range_validation():
    for bad in ("agent.gamma=1.5", "agent.learning_starts=1", "agent.batch_size=0", "train.total_steps=0", "agent.target_update.tau=0.1"):
        with pytest.raises(ConfigError):
            build_config("dqn", "cartpole", set_overrides=[bad])


def test_soft_target_requires_valid_tau_and_hash_is_stable():
    c = build_config("dqn", "cartpole", set_overrides=["agent.target_update.mode=soft", "agent.target_update.tau=0.1"])
    assert c.agent.target_update.tau == 0.1
    assert config_hash(c) == config_hash(build_config("dqn", "cartpole", set_overrides=["agent.target_update.mode=soft", "agent.target_update.tau=0.1"]))
    assert config_hash(c) != config_hash(build_config("dqn", "cartpole"))


def test_per_beta_steps_resolved_from_budget():
    c = build_config("rainbow", "cartpole", set_overrides=["train.total_steps=777"])
    assert c.agent.per.beta_steps == 777


def test_reserved_and_experiment_specs_are_disjoint():
    import yaml
    from uhqdqn.config import CONFIG_DIR
    pilot = yaml.safe_load(open(CONFIG_DIR / "experiments" / "pilot.yaml"))["experiment"]
    assert not set(pilot["seeds"]) & set(reserved_formal_seeds())
    formal = yaml.safe_load(open(CONFIG_DIR / "experiments" / "formal.yaml"))["experiment"]
    assert sorted(formal["environments"]) == sorted(ENV_SLUGS) and len(formal["environments"]) == 4
    assert sorted(formal["algorithms"]) == sorted(ALGOS)


def test_config_values_reach_components():
    """Configuration propagation: every listed setting is observable in the constructed component."""
    from uhqdqn.agents import build_agent
    cfg = tiny_cfg("dqn", "cartpole", agent__lr=0.0021, agent__gamma=0.93, agent__batch_size=24, agent__learning_starts=40,
                   agent__buffer_capacity=321, agent__hidden_sizes="[32,8]", agent__n_step=3)
    ag = build_agent(cfg, 4, 2)
    assert ag.optimizer.param_groups[0]["lr"] == 0.0021
    assert ag.nstep.gamma == 0.93 and ag.nstep.n == 3
    assert ag.buffer.capacity == 321
    linears = [m for m in ag.online.modules() if m.__class__.__name__ == "Linear"]
    assert [l.out_features for l in linears] == [32, 8, 2]
    seen = {}
    orig = ag.buffer.sample
    ag.buffer.sample = lambda bs, rng, beta=None: (seen.setdefault("bs", bs), orig(bs, rng, beta))[1]
    from helpers import fill_buffer
    fill_buffer(ag, 60)
    assert ag.update() is not None and seen["bs"] == 24
    # target interval / quantum / rainbow settings
    cfgq = tiny_cfg("hqdqn", "cartpole", quantum__n_qubits=6, quantum__n_layers=3, quantum__ansatz="basic_entangler")
    q = build_agent(cfgq, 4, 2).online
    assert q.quantum.q_weights.shape == (3, 6) and q.pre[-1].out_features == 6 and q.post[0].in_features == 6
    cfgr = tiny_cfg("rainbow", "cartpole", agent__rainbow__num_atoms=21, agent__rainbow__v_min=-5, agent__rainbow__v_max=7, agent__n_step=4)
    r = build_agent(cfgr, 4, 2)
    assert r.online.support.shape == (21,) and float(r.online.support[0]) == -5 and float(r.online.support[-1]) == 7 and r.nstep.n == 4
