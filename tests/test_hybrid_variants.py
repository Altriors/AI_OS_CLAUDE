"""Variants of the shared configurable DQNAgent, with emphasis on the hybrid quantum family."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from uhqdqn.agents import double_dqn_target
from uhqdqn.config import ACTIVE_ALGOS, ALL_ALGOS, ALGOS, ConfigError, build_config, config_from_dict, config_hash, is_canonical
from uhqdqn.variants import VARIANTS
from helpers import fill_buffer, make_agent, tiny_cfg


def test_frozen_v1_config_hashes_are_unchanged():
    """Runs produced by the first release must still match their stored config hash (resume / manifest verification)."""
    frozen = json.load(open(Path(__file__).parent / "frozen_config_hashes_v1.json"))
    assert len(frozen) == 16
    for key, h in frozen.items():
        algo, env = key.split("/")
        assert config_hash(build_config(algo, env, set_overrides=["agent.noisy=true", "agent.epsilon_start=0.0", "agent.epsilon_end=0.0"] if algo == "rainbow" else None)) == h, key  # historical Rainbow = NoisyNet-only


def test_original_flag_names_are_accepted_as_aliases():
    c = build_config("hqdqn", "cartpole", set_overrides=["agent.use_double=true", "agent.use_dueling=true", "agent.use_per=true", "agent.use_nstep=true", "agent.nstep_n=4"])
    a = c.agent
    assert (a.double, a.dueling, a.prioritized, a.n_step) == (True, True, True, 4) and not is_canonical(c)
    assert build_config("hqdqn", "cartpole", set_overrides=["agent.use_nstep=false"]).agent.n_step == 1
    assert build_config("hqdqn", "cartpole", set_overrides=["agent.use_nstep=true"]).agent.n_step == 3
    assert build_config("hqdqn", "cartpole", set_overrides=["agent.nstep_n=4"]).agent.n_step == 4
    with pytest.raises(ConfigError):  # contradiction inside ONE layer is an error ...
        config_from_dict({"agent": {"use_double": True, "double": False}})
    assert build_config("hqdqn", "cartpole", set_overrides=["agent.use_double=true", "agent.double=false"]).agent.double is False  # ... later layers override


@pytest.mark.planned
def test_double_hqdqn_flag_alias_planned():
    assert build_config("double_hqdqn", "cartpole", set_overrides=["agent.use_double=true"]).agent.double is True


@pytest.mark.planned
def test_registry_covers_required_experiment_variants():
    required = {"dqn", "double_dqn", "hqdqn", "double_hqdqn", "dueling_hqdqn", "per_hqdqn", "nstep_hqdqn", "combined_hqdqn", "rainbow", "classical_bottleneck_dqn", "frozen_hqdqn"}
    assert required <= set(ALL_ALGOS) and ALGOS == ("dqn", "double_dqn", "hqdqn", "rainbow")
    root = Path(__file__).parents[1] / "configs"
    assert all(((root / "algos") if a in ACTIVE_ALGOS else (root / "planned" / "algos")).joinpath(f"{a}.yaml").exists() for a in ALL_ALGOS)


@pytest.mark.parametrize("algo", [pytest.param(a, marks=() if a in ACTIVE_ALGOS else pytest.mark.planned) for a in ALL_ALGOS])
def test_every_variant_builds_audits_and_trains_one_update(algo):
    cfg, ag, _ = make_agent(algo)
    spec = VARIANTS[algo]
    assert is_canonical(cfg)
    au = ag.audit()
    assert au["prioritized_replay"] == spec.prioritized and au["nstep_window"] == spec.n_step and au["dueling_streams_present"] == spec.dueling
    if spec.family != "rainbow":
        assert au["target_rule_probe"].startswith("double_dqn_target" if spec.double else "dqn_target")
    assert (au["n_quantum_parameters"] > 0) == (spec.family == "hybrid")
    fill_buffer(ag, 80)
    m = ag.update()
    assert m is not None and np.isfinite(m["loss"])


@pytest.mark.planned
def test_incompatible_planned_combinations_fail_loudly():
    with pytest.raises(ConfigError, match="contradicts"):
        build_config("double_hqdqn", "cartpole", set_overrides=["agent.double=false"])
    for sets in (["quantum.n_layers=3"], ["quantum.ansatz=basic_entangler"], ["quantum.reupload=true"], ["quantum.train_circuit=false"]):
        with pytest.raises(ConfigError, match="not applicable"):
            build_config("classical_bottleneck_dqn", "cartpole", set_overrides=sets)


def test_incompatible_combinations_fail_loudly():
    with pytest.raises(ConfigError, match="rainbow"):
        build_config("dqn", "cartpole", set_overrides=["agent.network=rainbow"])
    with pytest.raises(ConfigError, match="quantum"):
        build_config("dqn", "cartpole", set_overrides=["quantum.n_qubits=5"])
    with pytest.raises(ConfigError, match="dueling_placement"):
        build_config("hqdqn", "cartpole", set_overrides=["quantum.dueling_placement=separate_circuits"])
    with pytest.raises(ConfigError, match="entangler_pattern"):
        build_config("hqdqn", "cartpole", set_overrides=["quantum.entangler_pattern=linear"])


@pytest.mark.planned
def test_double_hqdqn_uses_online_selection_and_target_evaluation():
    _, ag, _ = make_agent("double_hqdqn")
    _, base, _ = make_agent("hqdqn")
    fill_buffer(ag, 64)
    t = ag._tensors(ag.buffer.sample(16, np.random.default_rng(0)))
    for agent in (ag, base):
        agent.online.q_values = lambda x: torch.tensor([[10.0, 0.0]]).repeat(len(x), 1)
        agent.target.q_values = lambda x: torch.tensor([[1.0, 5.0]]).repeat(len(x), 1)
    live = t["discounts"] * (1 - t["terminated"])
    assert torch.allclose(ag.compute_target(t), t["rewards"] + live * 1.0) and torch.allclose(base.compute_target(t), t["rewards"] + live * 5.0)


@pytest.mark.planned
def test_double_hqdqn_target_on_real_quantum_networks_matches_pure_function():
    _, ag, _ = make_agent("double_hqdqn")
    for p in ag.target.parameters():
        p.data.add_(0.4 * torch.randn_like(p))
    fill_buffer(ag, 64)
    t = ag._tensors(ag.buffer.sample(16, np.random.default_rng(1)))
    with torch.no_grad():
        exp = double_dqn_target(t["rewards"], t["discounts"], t["terminated"], ag.online.q_values(t["next_obs"]), ag.target.q_values(t["next_obs"]))
    assert torch.allclose(ag.compute_target(t), exp)


@pytest.mark.planned
@pytest.mark.parametrize("placement", ["post_quantum", "separate_circuits"])
def test_dueling_hqdqn_identity_gradients_and_structure(placement):
    _, ag, _ = make_agent("dueling_hqdqn", quantum__dueling_placement=placement)
    net = ag.online
    x = torch.randn(6, 4)
    tr = net.forward_trace(x)
    q, v, adv = tr["q_values"], tr["value"], tr["advantage"]
    assert q.shape == (6, 2) and v.shape == (6, 1) and adv.shape == (6, 2)
    assert torch.allclose(q, v + adv - adv.mean(1, keepdim=True), atol=1e-6) and torch.allclose(q.mean(1, keepdim=True), v, atol=1e-5)
    n_circuits = sum(type(m).__name__ == "QuantumLayer" for m in net.modules())
    assert n_circuits == (2 if placement == "separate_circuits" else 1)
    q.pow(2).sum().backward()
    for name, p in net.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    assert any(p.grad.abs().sum() > 0 for n, p in net.named_parameters() if "q_weights" in n)


@pytest.mark.planned
def test_per_hqdqn_priorities_weights_and_beta():
    cfg, ag, _ = make_agent("per_hqdqn")
    assert type(ag.buffer).__name__ == "PrioritizedReplayBuffer" and ag.beta() == pytest.approx(cfg.agent.per.beta_start)
    fill_buffer(ag, 64)
    seen = {}
    orig = ag.buffer.sample
    ag.buffer.sample = lambda bs, rng, beta=None: seen.setdefault("b", orig(bs, rng, beta))
    orig_loss = ag._loss

    def spy(t):
        out = orig_loss(t)
        seen["prio"] = out[1].detach().clone()
        return out

    ag._loss = spy
    ag.update()
    b = seen["b"]
    assert b.weights.max() == pytest.approx(1.0) and (b.weights > 0).all()
    expect = (seen["prio"].numpy() + cfg.agent.per.eps) ** cfg.agent.per.alpha
    last = len(expect) - 1 - np.unique(b.indices[::-1], return_index=True)[1]  # duplicates: last write wins
    assert np.allclose(ag.buffer.sum_tree.get(b.indices)[last], expect[last], rtol=1e-5)
    assert ag.beta() > cfg.agent.per.beta_start


@pytest.mark.planned
def test_nstep_hqdqn_accumulation_boundaries_and_target():
    cfg, ag, _ = make_agent("nstep_hqdqn", agent__gamma=0.9)
    assert ag.nstep.n == 3
    o = np.zeros(4, np.float32)
    for i in range(3):
        ag.observe(o + i, 0, 1.0, o + i + 1, False, False)
    assert len(ag.buffer) == 1 and ag.buffer.rewards[0] == pytest.approx(1 + 0.9 + 0.81) and ag.buffer.discounts[0] == pytest.approx(0.729)
    ag.observe(o + 3, 1, 2.0, o + 4, True, False)  # terminal: flush windows without crossing the boundary
    n = len(ag.buffer)
    assert n == 4 and ag.buffer.terminated[1:n].tolist() == [1.0, 1.0, 1.0]
    ag.observe(o + 10, 0, 1.0, o + 11, False, False)  # new episode: nothing emitted yet
    assert len(ag.buffer) == n
    ag.target.q_values = lambda x: torch.tensor([[2.0, 8.0]]).repeat(len(x), 1)
    t = dict(next_obs=torch.zeros(1, 4), rewards=torch.tensor([2.71]), discounts=torch.tensor([0.729]), terminated=torch.tensor([0.0]))
    assert ag.compute_target(t).item() == pytest.approx(2.71 + 0.729 * 8)


@pytest.mark.planned
def test_combined_hqdqn_has_all_components_and_roundtrips():
    cfg, ag, _ = make_agent("combined_hqdqn", quantum__dueling_placement="separate_circuits")
    assert not is_canonical(cfg)
    au = ag.audit()
    assert au["target_rule_probe"].startswith("double") and au["prioritized_replay"] and au["nstep_window"] == 3 and au["dueling_streams_present"]
    fill_buffer(ag, 90)
    for _ in range(2):
        ag.update()
    _, ag2, _ = make_agent("combined_hqdqn", quantum__dueling_placement="separate_circuits")
    ag2.load_state_dict(ag.state_dict())
    x = torch.randn(5, 4)
    ag.online.eval(); ag2.online.eval()
    assert torch.allclose(ag.online(x), ag2.online(x)) and torch.equal(ag.online.quantum_adv.q_weights, ag2.online.quantum_adv.q_weights)


@pytest.mark.planned
def test_quantum_parameters_train_but_frozen_circuit_does_not():
    for algo, should_change in (("hqdqn", True), ("frozen_hqdqn", False)):
        _, ag, _ = make_agent(algo)
        fill_buffer(ag, 64)
        qw0, pre0 = ag.online.quantum.q_weights.detach().clone(), ag.online.pre[0].weight.detach().clone()
        for _ in range(3):
            ag.update()
        assert torch.equal(ag.online.quantum.q_weights.detach(), qw0) != should_change, algo
        assert not torch.equal(ag.online.pre[0].weight.detach(), pre0)


@pytest.mark.planned
def test_classical_bottleneck_control_has_no_circuit_and_comparable_size():
    _, ctrl, _ = make_agent("classical_bottleneck_dqn")
    _, hq, _ = make_agent("hqdqn")
    assert ctrl.n_quantum_parameters() == 0 and not any(type(m).__name__ == "QuantumLayer" for m in ctrl.online.modules())
    assert abs(ctrl.n_parameters() - hq.n_parameters()) <= 72
    tr = ctrl.online.forward_trace(torch.randn(3, 4))
    assert tr["features"].shape == (3, 4) and tr["features"].abs().max() <= 1
