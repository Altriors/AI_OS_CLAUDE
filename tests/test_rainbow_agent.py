import numpy as np
import pytest
import torch

import uhqdqn.agents.rainbow as rainbow_module
from helpers import fill_buffer, make_agent, tiny_cfg
from uhqdqn.metrics import TRAIN_FIELDS


def test_rainbow_has_every_component():
    cfg, ag, _ = make_agent("rainbow")
    a = cfg.agent
    assert a.double and a.dueling and a.prioritized and not a.noisy and a.distributional and a.n_step >= 2
    assert type(ag.buffer).__name__ == "PrioritizedReplayBuffer"
    assert type(ag.online).__name__ == "RainbowNetwork" and ag.nstep.n == a.n_step
    assert not any(type(m).__name__ == "NoisyLinear" for m in ag.online.modules())  # canonical Rainbow: epsilon-greedy


def test_rainbow_stores_nstep_transitions():
    cfg, ag, _ = make_agent("rainbow", agent__n_step=3, agent__gamma=0.9)
    o = np.zeros(4, np.float32)
    for i in range(3):
        ag.observe(o + i, 0, 1.0, o + i + 1, False, False)
    assert len(ag.buffer) == 1
    assert ag.buffer.rewards[0] == pytest.approx(1 + 0.9 + 0.81) and ag.buffer.discounts[0] == pytest.approx(0.729)
    assert np.allclose(ag.buffer.next_obs[0], o + 3)


def test_rainbow_priority_equals_per_sample_kl():
    cfg, ag, _ = make_agent("rainbow")
    fill_buffer(ag, 64)
    captured = {}
    orig_loss, orig_sample = ag._loss, ag.buffer.sample

    def loss(t):
        l, pr, ex = orig_loss(t)
        captured["pr"] = pr.clone()
        return l, pr, ex

    ag._loss = loss
    ag.buffer.sample = lambda bs, rng, beta=None: captured.setdefault("b", orig_sample(bs, rng, beta))
    ag.update()
    expected = (captured["pr"].numpy() + cfg.agent.per.eps) ** cfg.agent.per.alpha
    stored = ag.buffer.sum_tree.get(captured["b"].indices)
    # duplicate indices inside one batch keep the last writer; compare on unique indices only
    _, first = np.unique(captured["b"].indices[::-1], return_index=True)
    last_pos = len(expected) - 1 - first
    assert np.allclose(stored[last_pos], expected[last_pos], rtol=1e-5)
    assert (captured["pr"] >= 0).all()


def test_rainbow_uses_kl_priorities_and_cross_entropy_for_optimization(monkeypatch):
    cfg, ag, _ = make_agent("rainbow")
    fill_buffer(ag, 64)
    batch = ag.buffer.sample(8, np.random.default_rng(0))
    t = ag._tensors(batch)
    batch_size, atoms = t["obs"].shape[0], ag.online.num_atoms
    target = torch.zeros(batch_size, atoms, device=ag.device)
    target[:, 0] = 1.0
    target[1::2, 0] = 0.5
    target[1::2, 1] = 0.5
    captured = {}

    monkeypatch.setattr(rainbow_module, "project_distribution", lambda *args: target)
    original_log_probs = ag.online.log_probs

    def capture_log_probs(obs):
        log_probs = original_log_probs(obs)
        ar = torch.arange(batch_size, device=obs.device)
        captured["log_p_a"] = log_probs[ar, t["actions"]].detach()
        return log_probs

    monkeypatch.setattr(ag.online, "log_probs", capture_log_probs)
    loss, priorities, metrics = ag._loss(t)

    log_p_a = captured["log_p_a"]
    expected_ce = -(target * log_p_a).sum(dim=1)
    log_target = target.clamp_min(torch.finfo(target.dtype).tiny).log()
    expected_kl = (target * (log_target - log_p_a)).sum(dim=1).clamp_min(0.0)
    assert torch.allclose(priorities, expected_kl)
    assert not torch.allclose(priorities, expected_ce)
    assert torch.allclose(loss, (t["weights"] * expected_ce).mean())
    assert metrics["priority_kl"] == pytest.approx(float(expected_kl.mean().item()))
    assert "td_abs" not in metrics
    assert "priority_kl" in TRAIN_FIELDS

    ag.optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grads = [p.grad for p in ag.online.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(grad).all() for grad in grads)
    assert any(torch.count_nonzero(grad) for grad in grads)


def test_noisynet_ablation_exploration_is_noise_not_epsilon_and_eval_is_deterministic():
    cfg, ag, _ = make_agent("rainbow", agent__noisy=True, agent__epsilon_start=0.0, agent__epsilon_end=0.0)
    fill_buffer(ag, 40)
    assert cfg.agent.epsilon_start == 0.0 == cfg.agent.epsilon_end
    obs = np.random.default_rng(0).normal(size=4).astype(np.float32)
    ag.online.train()
    qs = []
    for _ in range(5):
        ag.online.reset_noise()
        with torch.no_grad():
            qs.append(ag.online.q_values(torch.as_tensor(obs)[None]).numpy().copy())
    assert not np.allclose(qs[0], qs[1])  # parametric noise perturbs the policy while training
    a1 = [ag.greedy_action(obs) for _ in range(10)]
    assert len(set(a1)) == 1 and ag.online.training  # greedy eval: deterministic, training mode restored


def test_rainbow_loss_decreases_on_fixed_batch():
    cfg, ag, _ = make_agent("rainbow", agent__lr=0.003, agent__prioritized="true")
    fill_buffer(ag, 64)
    ag.target.load_state_dict(ag.online.state_dict())
    ag.online.eval()  # remove noise so the objective is a fixed function of the parameters
    ag.target.eval()
    t = ag._tensors(ag.buffer.sample(32, np.random.default_rng(0)))
    losses = []
    for _ in range(60):
        ag.online.reset_noise()
        loss, _, _ = ag._loss(t)
        ag.optimizer.zero_grad(); loss.backward(); ag.optimizer.step()
        losses.append(loss.item())
    assert min(losses[-10:]) < losses[0]


@pytest.mark.parametrize("flag", ["agent.n_step=1", "agent.distributional=false"])
def test_rainbow_agent_cannot_be_built_without_components(flag):
    from uhqdqn.config import ConfigError
    with pytest.raises(ConfigError):
        tiny_cfg("rainbow", "cartpole", **{flag.split("=")[0].replace(".", "__"): flag.split("=")[1]})
