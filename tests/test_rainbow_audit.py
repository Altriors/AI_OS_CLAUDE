"""Structural verification of the real Rainbow implementation (not flag checks): every component must be exercised."""
import numpy as np
import pytest
import torch

import uhqdqn.agents.rainbow as rb
from helpers import fill_buffer, make_agent


def test_audit_reports_every_rainbow_component_noisynet_ablation():
    cfg, ag, _ = make_agent("rainbow", agent__noisy=True, agent__epsilon_start=0.0, agent__epsilon_end=0.0)
    au = ag.audit()
    assert au["network_class"] == "RainbowNetwork" and au["noisy_layers"] == 4 and au["dueling_streams_present"]
    assert au["prioritized_replay"] and au["nstep_window"] == 3 and au["c51_projection_calls_in_loss"] == 1 and au["atoms"] == 51


def test_loss_calls_c51_projection_with_discounted_nstep_arguments(monkeypatch):
    cfg, ag, _ = make_agent("rainbow", agent__gamma=0.9)
    fill_buffer(ag, 90, terminal_prob=0.2)
    t = ag._tensors(ag.buffer.sample(32, np.random.default_rng(0)))
    calls = []
    orig = rb.project_distribution
    monkeypatch.setattr(rb, "project_distribution", lambda *a: (calls.append(a), orig(*a))[1])
    ag._loss(t)
    assert len(calls) == 1
    _, rewards, discounts, support = calls[0]
    assert torch.allclose(discounts, t["discounts"] * (1 - t["terminated"]))  # gamma^k, zeroed at terminal states
    allowed = np.array([0.9 ** k for k in (1, 2, 3)])
    assert all(np.abs(allowed - d).min() < 1e-5 for d in t["discounts"].unique().numpy())
    assert (discounts == 0).any() and torch.equal(support, ag.online.support)


def test_double_action_selection_online_net_evaluation_target_net(monkeypatch):
    cfg, ag, _ = make_agent("rainbow")
    A, N, B = 2, ag.online.num_atoms, 8
    fill_buffer(ag, 40)
    t = ag._tensors(ag.buffer.sample(B, np.random.default_rng(0)))

    def peaked(atoms_per_action):
        p = torch.zeros(B, A, N)
        for a, atom in enumerate(atoms_per_action):
            p[:, a, atom] = 1.0
        return p

    ag.online.probs = lambda x: peaked([N - 1, 0])  # ONLINE net believes action 0 is best
    ag.target.probs = lambda x: peaked([10, 40])    # TARGET net's own argmax would be action 1
    seen = []
    orig = rb.project_distribution
    monkeypatch.setattr(rb, "project_distribution", lambda p, *a: (seen.append(p.clone()), orig(p, *a))[1])
    ag._loss(t)
    assert (seen[0].argmax(1) == 10).all()  # evaluated action 0 under the target net (online selection), not action 1
    ag.online.__dict__.pop("probs"); ag.target.__dict__.pop("probs")


def test_nstep_per_and_noisy_exploration_are_active_in_the_noisynet_ablation():
    cfg, ag, _ = make_agent("rainbow", agent__n_step=3, agent__gamma=0.9, agent__noisy=True, agent__epsilon_start=0.0, agent__epsilon_end=0.0)
    o = np.zeros(4, np.float32)
    for i in range(3):
        ag.observe(o + i, 0, 1.0, o + i + 1, False, False)
    assert ag.buffer.rewards[0] == pytest.approx(1 + 0.9 + 0.81) and ag.buffer.discounts[0] == pytest.approx(0.729)
    fill_buffer(ag, 64)
    eps0 = [m.weight_epsilon.clone() for m in ag.online.modules() if type(m).__name__ == "NoisyLinear"]
    ag.update()
    eps1 = [m.weight_epsilon for m in ag.online.modules() if type(m).__name__ == "NoisyLinear"]
    assert all(not torch.equal(a, b) for a, b in zip(eps0, eps1))  # noise resampled every update
    assert cfg.agent.epsilon_start == cfg.agent.epsilon_end == 0.0  # exploration is NOT epsilon-greedy


def test_rainbow_eval_is_deterministic_and_restores_mode():
    cfg, ag, _ = make_agent("rainbow")
    obs = np.random.default_rng(0).normal(size=4).astype(np.float32)
    assert len({ag.greedy_action(obs) for _ in range(10)}) == 1 and ag.online.training


def test_rainbow_loss_decreases_on_fixed_batch():
    cfg, ag, _ = make_agent("rainbow", agent__lr=0.003)
    fill_buffer(ag, 64)
    ag.target.load_state_dict(ag.online.state_dict())
    ag.online.eval(); ag.target.eval()
    t = ag._tensors(ag.buffer.sample(32, np.random.default_rng(0)))
    losses = []
    for _ in range(60):
        loss, _, _ = ag._loss(t)
        ag.optimizer.zero_grad(); loss.backward(); ag.optimizer.step()
        losses.append(loss.item())
    assert min(losses[-10:]) < losses[0]


def test_canonical_rainbow_audit_has_no_noisy_layers():
    cfg, ag, _ = make_agent("rainbow")
    au = ag.audit()
    assert au["noisy_layers"] == 0 and au["dueling_streams_present"] and au["prioritized_replay"] and au["nstep_window"] == 3 and au["atoms"] == 51
