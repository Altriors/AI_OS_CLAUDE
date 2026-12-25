"""Shared classical network components."""
from __future__ import annotations

from typing import List

import torch
from torch import nn


def build_mlp(in_dim: int, hidden: List[int], out_dim: int | None = None, activate_last: bool = False) -> nn.Sequential:
    layers: List[nn.Module] = []
    d = in_dim
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU()]
        d = h
    if out_dim is not None:
        layers.append(nn.Linear(d, out_dim))
    elif not activate_last and layers:
        layers = layers[:-1]
    return nn.Sequential(*layers)


class QModelBase(nn.Module):
    """Interface shared by all value networks: ``forward``/``q_values`` -> (B, n_actions)."""

    def q_values(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x)

    def reset_noise(self) -> None:  # no-op for deterministic networks
        return None


class MLPQNetwork(QModelBase):
    """Standard (optionally dueling) MLP Q-network."""

    def __init__(self, obs_dim: int, n_actions: int, hidden_sizes: List[int], dueling: bool = False):
        super().__init__()
        self.dueling = dueling
        if dueling:
            self.trunk = build_mlp(obs_dim, hidden_sizes, None, activate_last=True)
            self.value = nn.Linear(hidden_sizes[-1], 1)
            self.advantage = nn.Linear(hidden_sizes[-1], n_actions)
        else:
            self.net = build_mlp(obs_dim, hidden_sizes, n_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.dueling:
            return self.net(x)
        h = self.trunk(x)
        adv = self.advantage(h)
        return self.value(h) + adv - adv.mean(dim=1, keepdim=True)
