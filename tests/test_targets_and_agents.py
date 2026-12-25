import copy

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from uhqdqn.agents import build_agent, double_dqn_target, dqn_target
from uhqdqn.evaluation import evaluate_agent
from uhqdqn.seeding import get_rng_state
from helpers import fill_buffer, make_agent, tiny_cfg


def test_dqn_target_values_and_terminal_masking():
    r, d = torch.tensor([1.0, 2.0]), torch.tensor([0.9, 0.9])
    nq = torch.tensor([[1.0, 5.0], [3.0, 4.0]])
    y = dqn_target(r, d, torch.tensor([0.0, 1.0]), nq)
    assert torch.allclose(y, torch.tensor([1 + 0.9 * 5, 2.0]))  # terminal row does not bootstrap


def test_double_dqn_target_differs_from_dqn():
    r, d, term = torch.tensor([1.0, 2.0]), torch.tensor([0.9, 0.9]), torch.tensor([0.0, 0.0])
    q_online = torch.tensor([[9.0, 0.0], [0.0, 9.0]])  # online picks actions [0, 1]
    q_target = torch.tensor([[1.0, 5.0], [3.0, 4.0]])
    ddqn = double_dqn_target(r, d, term, q_online, q_target)
    dqn = dqn_target(r, d, term, q_target)
    assert torch.allclose(ddqn, torch.tensor([1 + 0.9 * 1.0, 2 + 0.9 * 4.0]))  # target-net value at ONLINE argmax
    assert torch.allclose(dqn, torch.tensor([1 + 0.9 * 5.0, 2 + 0.9 * 4.0]))   # max of target net
    assert not torch.allclose(ddqn, dqn)
    assert torch.allclose(double_dqn_target(r, d, torch.ones(2), q_online, q_target), r)  # terminal masking


def test_nstep_discount_is_applied_to_bootstrap():
    y = dqn_target(torch.tensor([1.0]), torch.tensor([0.5 ** 3]), torch.tensor([0.0]), torch.tensor([[2.0, 8.0]]))
    assert y.item() == pytest.approx(1 + 0.125 * 8)


def _batch_tensors(ag, n=16, seed=0):
    fill_buffer(ag, 64, seed)
    return ag._tensors(ag.buffer.sample(n, np.random.default_rng(1)))


def test_agent_compute_target_matches_pure_functions_dqn_and_double():
    for algo in ("dqn", "double_dqn"):
        cfg, ag, _ = make_agent(algo)
        for p in ag.target.parameters():  # make target differ from online
            p.data.add_(0.3 * torch.randn_like(p))
        t = _batch_tensors(ag)
        with torch.no_grad():
            qn_t, qn_o = ag.target.q_values(t["next_obs"]), ag.online.q_values(t["next_obs"])
        expected = (double_dqn_target(t["rewards"], t["discounts"], t["terminated"], qn_o, qn_t) if algo == "double_dqn"
                    else dqn_target(t["rewards"], t["discounts"], t["terminated"], qn_t))
        assert torch.allclose(ag.compute_target(t), expected)


def _const_head(net, bias):
    last = [m for m in net.modules() if isinstance(m, torch.nn.Linear)][-1]
    last.weight.data.zero_()
    last.bias.data.copy_(torch.tensor(bias))


def test_dqn_and_double_dqn_agents_give_different_targets_when_nets_differ():
    """Online net prefers action 0 (Q=[10,0]); target net prefers action 1 (Q=[1,5]) -> DQN bootstraps 5, Double DQN 1."""
    t = None
    outs = {}
    for algo in ("dqn", "double_dqn"):
        _, ag, _ = make_agent(algo)
        _const_head(ag.online, [10.0, 0.0])
        _const_head(ag.target, [1.0, 5.0])
        if t is None:
            fill_buffer(ag, 64)
            t = ag._tensors(ag.buffer.sample(16, np.random.default_rng(1)))
        outs[algo] = ag.compute_target(t)
    nonterm = t["terminated"] == 0
    assert nonterm.any()
    expect_dqn = t["rewards"] + t["discounts"] * (1 - t["terminated"]) * 5.0
    expect_ddqn = t["rewards"] + t["discounts"] * (1 - t["terminated"]) * 1.0
    assert torch.allclose(outs["dqn"], expect_dqn, atol=1e-5) and torch.allclose(outs["double_dqn"], expect_ddqn, atol=1e-5)
    assert not torch.allclose(outs["dqn"][nonterm], outs["double_dqn"][nonterm])


@pytest.mark.parametrize("loss", ["huber", "mse"])
def test_loss_matches_manual_computation(loss):
    cfg, ag, _ = make_agent("dqn", agent__loss=loss)
    t = _batch_tensors(ag)
    got, prio, _ = ag._loss(t)
    q = ag.online(t["obs"]).gather(1, t["actions"][:, None]).squeeze(1)
    y = ag.compute_target(t)
    d = q - y
    if loss == "huber":  # explicit definition: 0.5 d^2 if |d|<1 else |d|-0.5
        ref = torch.where(d.abs() < 1, 0.5 * d ** 2, d.abs() - 0.5)
    else:
        ref = d ** 2
    assert got.item() == pytest.approx(ref.mean().item(), rel=1e-5)
    assert torch.allclose(prio, (y - q).abs().detach(), atol=1e-6)


def test_update_changes_online_but_not_target_and_clips_gradients():
    cfg, ag, _ = make_agent("dqn")
    fill_buffer(ag, 64)
    before_o = copy.deepcopy(ag.online.state_dict())
    before_t = copy.deepcopy(ag.target.state_dict())
    m = ag.update()
    assert m["loss"] >= 0 and m["grad_norm"] >= 0
    assert any(not torch.equal(before_o[k], v) for k, v in ag.online.state_dict().items())
    assert all(torch.equal(before_t[k], v) for k, v in ag.target.state_dict().items())  # interval=10 not yet reached
    assert ag.update_steps == 1


def test_hard_target_sync_schedule():
    cfg, ag, _ = make_agent("dqn")  # interval = 10 updates
    fill_buffer(ag, 64)
    for i in range(1, 25):
        ag.update()
        same = all(torch.equal(p, q) for p, q in zip(ag.online.parameters(), ag.target.parameters()))
        if i % 10 == 0:
            assert same, f"target must equal online right after update {i}"
        else:
            assert not same


def test_soft_target_sync_is_polyak_average():
    cfg, ag, _ = make_agent("dqn", agent__target_update__mode="soft", agent__target_update__tau=0.25, agent__target_update__interval=1)
    for p in ag.online.parameters():
        p.data.add_(1.0)
    tgt0 = [p.clone() for p in ag.target.parameters()]
    ag.soft_sync_target(0.25)
    for t0, t, o in zip(tgt0, ag.target.parameters(), ag.online.parameters()):
        assert torch.allclose(t, 0.75 * t0 + 0.25 * o)


def test_warmup_blocks_learning_and_forces_random_actions():
    cfg, ag, _ = make_agent("dqn", agent__epsilon_start=0.0, agent__epsilon_end=0.0)
    assert not ag.is_warm() and ag.update() is None
    obs = np.zeros(4, np.float32)
    assert {ag.select_action(obs) for _ in range(60)} == {0, 1}  # random while cold even though epsilon = 0
    fill_buffer(ag, 40)
    assert ag.is_warm()
    assert len({ag.select_action(obs) for _ in range(60)}) == 1  # greedy once warm with epsilon = 0
    assert ag.update() is not None


def test_epsilon_schedule_linear_and_clamped():
    cfg, ag, _ = make_agent("dqn", agent__epsilon_start=1.0, agent__epsilon_end=0.1, agent__epsilon_decay_steps=100)
    assert ag.epsilon() == 1.0
    ag.env_steps = 50
    assert ag.epsilon() == pytest.approx(0.55)
    ag.env_steps = 10_000
    assert ag.epsilon() == pytest.approx(0.1)


def test_prioritized_beta_anneals_to_one():
    cfg, ag, _ = make_agent("double_dqn", agent__prioritized="true", agent__per__beta_start=0.4, agent__per__beta_steps=100)
    assert ag.beta() == pytest.approx(0.4)
    ag.update_steps = 50
    assert ag.beta() == pytest.approx(0.7)
    ag.update_steps = 500
    assert ag.beta() == pytest.approx(1.0)


def test_prioritized_dqn_updates_priorities_exactly():
    cfg, ag, _ = make_agent("dqn", agent__prioritized="true")
    fill_buffer(ag, 64)
    ag._loss = lambda t: (torch.zeros((), requires_grad=True) + (ag.online(t["obs"]).sum() * 0), torch.full((16,), 0.5), {})
    last = {}
    orig = ag.buffer.sample
    ag.buffer.sample = lambda bs, rng, beta=None: last.setdefault("b", orig(bs, rng, beta))
    ag.update()
    idx = last["b"].indices
    expected = (0.5 + cfg.agent.per.eps) ** cfg.agent.per.alpha
    assert np.allclose(ag.buffer.sum_tree.get(idx), expected)


@pytest.mark.parametrize("algo", ["dqn", "double_dqn", "hqdqn", "rainbow"])
def test_evaluation_does_not_modify_training_state(algo):
    cfg, ag, env = make_agent(algo)
    fill_buffer(ag, 40)
    ag.update()
    sd = {k: v.clone() for k, v in ag.online.state_dict().items()}
    rng_before = get_rng_state()
    counters = (ag.env_steps, ag.update_steps, len(ag.buffer), ag.rng.bit_generator.state["state"]["state"], ag.online.training)
    evaluate_agent(ag, env, [1, 2], epsilon=0.3, eps_seed=0)
    assert all(torch.equal(sd[k], v) for k, v in ag.online.state_dict().items())
    after = get_rng_state()
    assert torch.equal(rng_before["torch"], after["torch"]) and rng_before["python"] == after["python"]
    assert (ag.env_steps, ag.update_steps, len(ag.buffer), ag.rng.bit_generator.state["state"]["state"], ag.online.training) == counters


def test_termination_and_truncation_are_stored_differently():
    from uhqdqn.envs import make_env
    cfg = tiny_cfg("dqn", "cartpole", env__max_episode_steps=6, agent__learning_starts=16, agent__batch_size=16)
    env = make_env(cfg.env)
    ag = build_agent(cfg, 4, 2)
    # truncation: alternate actions keep the pole up for 6 steps -> truncated, NOT terminated
    obs, _ = env.reset(seed=3)
    for t in range(6):
        nxt, r, term, trunc, info = env.step(t % 2)
        ag.observe(obs, t % 2, r, nxt, term, trunc)
        obs = nxt
    assert trunc and not term
    last = ag.buffer.size - 1
    assert ag.buffer.terminated[last] == 0.0  # truncated => still bootstraps
    assert np.allclose(ag.buffer.next_obs[last], nxt)  # true final observation kept
    # termination: constant action topples the pole
    cfg2 = tiny_cfg("dqn", "cartpole")
    env2, ag2 = make_env(cfg2.env), build_agent(cfg2, 4, 2)
    obs, _ = env2.reset(seed=3)
    done = False
    while not done:
        nxt, r, term, trunc, _ = env2.step(0)
        ag2.observe(obs, 0, r, nxt, term, trunc)
        obs, done = nxt, term or trunc
    assert term and ag2.buffer.terminated[ag2.buffer.size - 1] == 1.0


def test_same_seed_same_init_different_seed_different_init():
    _, a, _ = make_agent("dqn", seed=5)
    torch.manual_seed(999)  # disturbing global RNG must not matter
    _, b, _ = make_agent("dqn", seed=5)
    _, c, _ = make_agent("dqn", seed=6)
    pa, pb, pc = (torch.cat([p.flatten() for p in x.online.parameters()]) for x in (a, b, c))
    assert torch.equal(pa, pb) and not torch.equal(pa, pc)
