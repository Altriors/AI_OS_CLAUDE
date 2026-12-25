"""Rainbow DQN: Double + Prioritized replay + Dueling + n-step + Distributional (C51); exploration is epsilon-greedy (canonical) or NoisyNet (ablation)."""
from __future__ import annotations

from typing import Dict, Tuple

import torch

from ..models.rainbow import project_distribution
from .base import ValueBasedAgent


class RainbowAgent(ValueBasedAgent):
    algo = "rainbow"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        a = self.cfg.agent
        assert a.double and a.dueling and a.prioritized and a.distributional and a.n_step >= 2

    def _audit_probes(self):
        import sys
        mod = sys.modules[__name__]
        calls = []
        orig = mod.project_distribution
        mod.project_distribution = lambda *a, **k: (calls.append(1), orig(*a, **k))[1]
        try:
            B = 2
            t = dict(obs=torch.zeros(B, self.obs_dim), next_obs=torch.zeros(B, self.obs_dim), rewards=torch.zeros(B),
                     terminated=torch.zeros(B), discounts=torch.full((B,), 0.9), weights=torch.ones(B), actions=torch.zeros(B, dtype=torch.int64))
            self._loss(t)
        finally:
            mod.project_distribution = orig
        return {"c51_projection_calls_in_loss": len(calls), "atoms": int(self.online.support.numel()),
                "support": [float(self.online.support[0]), float(self.online.support[-1])]}

    def _loss(self, t) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
        B = t["obs"].shape[0]
        ar = torch.arange(B, device=t["obs"].device)
        self.online.reset_noise()
        self.target.reset_noise()
        log_p_a = self.online.log_probs(t["obs"])[ar, t["actions"]]  # (B, atoms)
        with torch.no_grad():
            # Double-DQN action selection with the online net, evaluation with the target net.
            q_next = (self.online.probs(t["next_obs"]) * self.online.support).sum(dim=2)
            a_star = q_next.argmax(dim=1)
            p_next = self.target.probs(t["next_obs"])[ar, a_star]
            m = project_distribution(p_next, t["rewards"], t["discounts"] * (1.0 - t["terminated"]), self.online.support)
        # Optimisation loss: importance-weighted CROSS-ENTROPY. PER priorities: per-sample KL(target || predicted) (>= 0), computed separately.
        per_sample_ce = -(m * log_p_a).sum(dim=1)
        loss = (t["weights"] * per_sample_ce).mean()
        with torch.no_grad():
            log_m = m.clamp_min(torch.finfo(m.dtype).tiny).log()
            per_sample_kl = (m * (log_m - log_p_a)).sum(dim=1).clamp_min(0.0)
            mean_q = float((log_p_a.exp() * self.online.support).sum(dim=1).mean().item())
        return loss, per_sample_kl, {"mean_q": mean_q, "priority_kl": float(per_sample_kl.mean().item())}
