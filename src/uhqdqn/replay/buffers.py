"""Replay-buffer abstractions and the uniform ring buffer."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np


@dataclass
class Batch:
    obs: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray  # (n-step) discounted return
    next_obs: np.ndarray
    terminated: np.ndarray  # 1.0 => no bootstrap
    discounts: np.ndarray  # gamma^k applied to the bootstrap value
    weights: np.ndarray  # importance-sampling weights (ones for uniform replay)
    indices: np.ndarray


class ReplayBuffer(ABC):
    _FIELDS = ("obs", "actions", "rewards", "next_obs", "terminated", "discounts")

    def __init__(self, capacity: int, obs_dim: int):
        self.capacity, self.obs_dim = int(capacity), int(obs_dim)
        self.obs = np.zeros((capacity, obs_dim), np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), np.float32)
        self.actions = np.zeros(capacity, np.int64)
        self.rewards = np.zeros(capacity, np.float32)
        self.terminated = np.zeros(capacity, np.float32)
        self.discounts = np.zeros(capacity, np.float32)
        self.pos, self.size = 0, 0

    def __len__(self) -> int:
        return self.size

    def add(self, obs, action, reward, next_obs, terminated, discount) -> int:
        i = self.pos
        self.obs[i], self.actions[i], self.rewards[i] = obs, action, reward
        self.next_obs[i], self.terminated[i], self.discounts[i] = next_obs, float(terminated), discount
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        return i

    def _gather(self, idx: np.ndarray, weights: np.ndarray) -> Batch:
        return Batch(self.obs[idx], self.actions[idx], self.rewards[idx], self.next_obs[idx],
                     self.terminated[idx], self.discounts[idx], weights.astype(np.float32), idx)

    @abstractmethod
    def sample(self, batch_size: int, rng: np.random.Generator, beta: Optional[float] = None) -> Batch: ...

    def update_priorities(self, indices: np.ndarray, priorities: np.ndarray) -> None:
        """No-op for uniform replay."""

    def state_dict(self) -> Dict[str, Any]:
        n = self.size
        d = {f: getattr(self, f)[:n].copy() for f in self._FIELDS}
        d.update(pos=self.pos, size=self.size, capacity=self.capacity)
        return d

    def load_state_dict(self, d: Dict[str, Any]) -> None:
        if d["capacity"] != self.capacity:
            raise ValueError(f"replay capacity mismatch: checkpoint {d['capacity']} vs configured {self.capacity}")
        n = int(d["size"])
        for f in self._FIELDS:
            getattr(self, f)[:n] = d[f]
        self.pos, self.size = int(d["pos"]), n


class UniformReplayBuffer(ReplayBuffer):
    def sample(self, batch_size, rng, beta=None) -> Batch:
        if self.size < 1:
            raise RuntimeError("cannot sample from an empty replay buffer")
        idx = rng.integers(0, self.size, size=batch_size)
        return self._gather(idx, np.ones(batch_size, np.float32))
