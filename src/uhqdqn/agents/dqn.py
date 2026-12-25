"""Normal DQN, Double DQN and Hybrid Quantum DQN (scalar Q-value family)."""
from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn.functional as F

from .base import ValueBasedAgent
from .targets import double_dqn_target, dqn_target


class DQNAgent(ValueBasedAgent):
    """Scalar-Q agent. ``cfg.agent.double`` selects the target (False -> DQN, True -> Double DQN)."""

    algo = "dqn"

    def compute_target(self, t: Dict[str, torch.Tensor]) -> torch.Tensor:
        with torch.no_grad():
            next_q_target = self.target.q_values(t["next_obs"])
            if self.cfg.agent.double:
                next_q_online = self.online.q_values(t["next_obs"])
                return double_dqn_target(t["rewards"], t["discounts"], t["terminated"], next_q_online, next_q_target)
            return dqn_target(t["rewards"], t["discounts"], t["terminated"], next_q_target)

    def _audit_probes(self):
        """Feed known Q-values through compute_target: online prefers action 0 (Q=[10,0]), target prefers action 1 (Q=[1,5])."""
        z = torch.zeros(1, self.obs_dim)
        t = dict(next_obs=z, rewards=torch.zeros(1), discounts=torch.ones(1), terminated=torch.zeros(1))
        self.online.q_values = lambda x: torch.tensor([[10.0, 0.0]])
        self.target.q_values = lambda x: torch.tensor([[1.0, 5.0]])
        try:
            y = float(self.compute_target(t).item())
        finally:
            self.online.__dict__.pop("q_values", None)
            self.target.__dict__.pop("q_values", None)
        rule = {1.0: "double_dqn_target (online selects, target evaluates)", 5.0: "dqn_target (max of target network)"}.get(y, f"unknown({y})")
        return {"target_rule_probe": rule}

    def _loss(self, t) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
        q = self.online.q_values(t["obs"])
        q_a = q.gather(1, t["actions"].unsqueeze(1)).squeeze(1)
        y = self.compute_target(t)
        per_sample = F.smooth_l1_loss(q_a, y, reduction="none") if self.cfg.agent.loss == "huber" else F.mse_loss(q_a, y, reduction="none")
        loss = (t["weights"] * per_sample).mean()
        td = (y - q_a).detach()
        return loss, td.abs(), {"mean_q": float(q_a.mean().item()), "td_abs": float(td.abs().mean().item())}


class DoubleDQNAgent(DQNAgent):
    algo = "double_dqn"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert self.cfg.agent.double, "DoubleDQNAgent requires agent.double=true (resolved by config validation)"


class HQDQNAgent(DQNAgent):
    """Hybrid Quantum DQN: identical learner, but Q-values come from the hybrid quantum-classical network."""

    algo = "hqdqn"
