"""Pure TD-target functions (unit-tested independently of any agent).

All targets use the n-step form  y = R_n + d * (1 - terminated) * V_next, where d = gamma^k is the stored
bootstrap discount (k = actual window length, 1 for ordinary one-step learning). ``terminated`` (true terminal
state) blocks bootstrapping; ``truncated`` episode ends do NOT (they are stored as terminated=0).
"""
from __future__ import annotations

import torch


def dqn_target(rewards: torch.Tensor, discounts: torch.Tensor, terminated: torch.Tensor, next_q_target: torch.Tensor) -> torch.Tensor:
    """Standard DQN: both action selection and evaluation use the TARGET network (max operator)."""
    return rewards + discounts * (1.0 - terminated) * next_q_target.max(dim=1).values


def double_dqn_target(rewards: torch.Tensor, discounts: torch.Tensor, terminated: torch.Tensor,
                      next_q_online: torch.Tensor, next_q_target: torch.Tensor) -> torch.Tensor:
    """Double DQN: ONLINE network selects argmax action, TARGET network evaluates it."""
    best = next_q_online.argmax(dim=1, keepdim=True)
    return rewards + discounts * (1.0 - terminated) * next_q_target.gather(1, best).squeeze(1)
