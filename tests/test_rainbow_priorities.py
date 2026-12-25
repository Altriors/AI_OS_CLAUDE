"""Rainbow: the optimisation loss is weighted CROSS-ENTROPY; PER priorities are per-sample KL(target || predicted) >= 0 (computed separately)."""
import numpy as np
import torch

from helpers import fill_buffer, make_agent
from uhqdqn.models.rainbow import project_distribution

NOISYNET = dict(agent__noisy=True, agent__epsilon_start=0.0, agent__epsilon_end=0.0)


def _batch(ag, B=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    return dict(obs=torch.randn(B, ag.obs_dim, generator=g), next_obs=torch.randn(B, ag.obs_dim, generator=g), rewards=torch.randn(B, generator=g),
                terminated=(torch.rand(B, generator=g) < 0.2).float(), discounts=torch.full((B,), 0.9), weights=torch.rand(B, generator=g) + 0.1,
                actions=torch.randint(0, ag.n_actions, (B,), generator=g))


def _reference(ag, t):
    """Independent recomputation (epsilon-greedy Rainbow has no noise, so it is deterministic)."""
    ar = torch.arange(t["obs"].shape[0])
    with torch.no_grad():
        log_p = ag.online.log_probs(t["obs"])[ar, t["actions"]]
        a_star = (ag.online.probs(t["next_obs"]) * ag.online.support).sum(dim=2).argmax(dim=1)
        m = project_distribution(ag.target.probs(t["next_obs"])[ar, a_star], t["rewards"], t["discounts"] * (1.0 - t["terminated"]), ag.online.support)
        ce = -(m * log_p).sum(dim=1)
        entropy = -(m * m.clamp_min(1e-30).log()).sum(dim=1)
        return ce, ce - entropy, m, log_p


def test_loss_is_weighted_cross_entropy_and_priorities_are_kl():
    _, ag, _ = make_agent("rainbow")
    t = _batch(ag)
    loss, prio, extra = ag._loss(t)
    ce, kl, m, log_p = _reference(ag, t)
    assert torch.allclose(loss, (t["weights"] * ce).mean(), atol=1e-5)  # optimisation: weighted cross-entropy
    assert torch.allclose(prio, kl, atol=1e-4)  # priorities: KL = CE - H(m)
    assert (prio >= 0).all()
    assert not torch.allclose(prio, ce, atol=1e-3)  # NOT the cross-entropy (the regression this test guards against)
    assert abs(extra["priority_kl"] - float(kl.mean())) < 1e-4 and "td_abs" not in extra


def test_gradient_comes_from_cross_entropy_not_from_the_priorities():
    _, ag, _ = make_agent("rainbow")
    loss, prio, _ = ag._loss(_batch(ag))
    assert loss.requires_grad and not prio.requires_grad


def test_update_feeds_kl_priorities_to_the_buffer_and_reports_priority_kl():
    _, ag, _ = make_agent("rainbow")
    fill_buffer(ag, 256)
    seen = {}
    orig = ag.buffer.update_priorities
    ag.buffer.update_priorities = lambda idx, p: (seen.update(p=np.array(p)), orig(idx, p))[1]
    metrics = ag.update()
    assert metrics is not None and "priority_kl" in metrics and "td_abs" not in metrics
    assert (seen["p"] >= 0).all() and abs(float(seen["p"].mean()) - metrics["priority_kl"]) < 1e-4


def test_noisynet_ablation_uses_the_same_ce_loss_and_kl_priorities():
    _, ag, _ = make_agent("rainbow", **NOISYNET)
    loss, prio, extra = ag._loss(_batch(ag))
    assert (prio >= 0).all() and "priority_kl" in extra and "td_abs" not in extra and loss.requires_grad
