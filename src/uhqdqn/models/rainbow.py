"""Rainbow network components: factorised noisy linear layers, dueling distributional head, and C51 projection."""
from __future__ import annotations

import math
from typing import List

import torch
import torch.nn.functional as F
from torch import nn

from .mlp import QModelBase, build_mlp


class NoisyLinear(nn.Module):
    """Factorised-Gaussian NoisyNet layer (Fortunato et al., 2018).

    train() mode: y = (mu_w + sigma_w * eps_w) x + (mu_b + sigma_b * eps_b), eps_w = f(eps_out) f(eps_in)^T, f(x)=sgn(x)sqrt|x|.
    eval()  mode: noise disabled (uses the means), so evaluation is deterministic.
    """

    def __init__(self, in_features: int, out_features: int, std_init: float = 0.5):
        super().__init__()
        self.in_features, self.out_features, self.std_init = in_features, out_features, std_init
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_sigma = nn.Parameter(torch.empty(out_features, in_features))
        self.bias_mu = nn.Parameter(torch.empty(out_features))
        self.bias_sigma = nn.Parameter(torch.empty(out_features))
        self.register_buffer("weight_epsilon", torch.zeros(out_features, in_features))
        self.register_buffer("bias_epsilon", torch.zeros(out_features))
        self.reset_parameters()
        self.reset_noise()

    def reset_parameters(self) -> None:
        bound = 1.0 / math.sqrt(self.in_features)
        self.weight_mu.data.uniform_(-bound, bound)
        self.weight_sigma.data.fill_(self.std_init / math.sqrt(self.in_features))
        self.bias_mu.data.uniform_(-bound, bound)
        self.bias_sigma.data.fill_(self.std_init / math.sqrt(self.out_features))

    @staticmethod
    def _f(n: int) -> torch.Tensor:
        x = torch.randn(n)
        return x.sign() * x.abs().sqrt()

    def reset_noise(self) -> None:
        eps_in, eps_out = self._f(self.in_features), self._f(self.out_features)
        self.weight_epsilon.copy_(torch.outer(eps_out, eps_in))
        self.bias_epsilon.copy_(eps_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            return F.linear(x, self.weight_mu + self.weight_sigma * self.weight_epsilon,
                            self.bias_mu + self.bias_sigma * self.bias_epsilon)
        return F.linear(x, self.weight_mu, self.bias_mu)


class RainbowNetwork(QModelBase):
    """Dueling + noisy + distributional (C51) network. ``forward`` returns expected Q-values (B, A)."""

    def __init__(self, obs_dim: int, n_actions: int, hidden_sizes: List[int], num_atoms: int,
                 v_min: float, v_max: float, noisy_std: float = 0.5, noisy: bool = True):
        super().__init__()
        self.n_actions, self.num_atoms = n_actions, num_atoms
        self.trunk = build_mlp(obs_dim, hidden_sizes, None, activate_last=True)
        h = hidden_sizes[-1]
        lin = (lambda i, o: NoisyLinear(i, o, noisy_std)) if noisy else (lambda i, o: nn.Linear(i, o))  # noisy=False: ablation only
        self.value = nn.Sequential(lin(h, h), nn.ReLU(), lin(h, num_atoms))
        self.advantage = nn.Sequential(lin(h, h), nn.ReLU(), lin(h, n_actions * num_atoms))
        self.register_buffer("support", torch.linspace(v_min, v_max, num_atoms))

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        h = self.trunk(x)
        v = self.value(h).view(-1, 1, self.num_atoms)
        a = self.advantage(h).view(-1, self.n_actions, self.num_atoms)
        return v + a - a.mean(dim=1, keepdim=True)

    def log_probs(self, x: torch.Tensor) -> torch.Tensor:
        return F.log_softmax(self.logits(x), dim=2)

    def probs(self, x: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.logits(x), dim=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.probs(x) * self.support).sum(dim=2)

    def reset_noise(self) -> None:
        for m in self.modules():
            if isinstance(m, NoisyLinear):
                m.reset_noise()


def project_distribution(next_probs: torch.Tensor, rewards: torch.Tensor, discounts: torch.Tensor, support: torch.Tensor) -> torch.Tensor:
    """Categorical (C51) projection of the distribution of  r + discount * z  onto the fixed support.

    next_probs: (B, atoms) target-network probabilities of the selected next action.
    rewards:    (B,) (n-step) returns.   discounts: (B,) = gamma^k * (1 - terminated).
    Returns (B, atoms) projected target distribution (rows sum to 1).
    """
    B, atoms = next_probs.shape
    v_min, v_max = float(support[0]), float(support[-1])
    delta_z = (v_max - v_min) / (atoms - 1)
    tz = (rewards.unsqueeze(1) + discounts.unsqueeze(1) * support.unsqueeze(0)).clamp(v_min, v_max)
    b = (tz - v_min) / delta_z
    lower, upper = b.floor().long(), b.ceil().long()
    # when b is exactly an atom index, lower == upper and both interpolation weights vanish -> fix indices
    lower[(upper > 0) & (lower == upper)] -= 1
    upper[(lower < atoms - 1) & (lower == upper)] += 1
    m = torch.zeros(B, atoms, dtype=next_probs.dtype, device=next_probs.device)
    offset = (torch.arange(B, device=next_probs.device) * atoms).unsqueeze(1)
    m.view(-1).index_add_(0, (lower + offset).view(-1), (next_probs * (upper.to(b.dtype) - b)).view(-1))
    m.view(-1).index_add_(0, (upper + offset).view(-1), (next_probs * (b - lower.to(b.dtype))).view(-1))
    return m
