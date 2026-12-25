"""Proportional prioritized experience replay (Schaul et al., 2016) with a vectorised sum tree."""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from .buffers import Batch, ReplayBuffer


class SumTree:
    """Binary sum tree over a power-of-two number of leaves (float64)."""

    def __init__(self, capacity: int):
        self.leaves = 1
        while self.leaves < capacity:
            self.leaves *= 2
        self.tree = np.zeros(2 * self.leaves, np.float64)

    @property
    def total(self) -> float:
        return float(self.tree[1])

    def get(self, data_idx: np.ndarray) -> np.ndarray:
        return self.tree[self.leaves + np.asarray(data_idx)]

    def set(self, data_idx: np.ndarray, values: np.ndarray) -> None:
        idx = np.asarray(data_idx, dtype=np.int64) + self.leaves
        self.tree[idx] = values  # for duplicate indices the last value wins
        nodes = np.unique(idx // 2)
        while True:
            self.tree[nodes] = self.tree[2 * nodes] + self.tree[2 * nodes + 1]
            if nodes[0] <= 1:
                break
            nodes = np.unique(nodes // 2)

    def find(self, targets: np.ndarray) -> np.ndarray:
        """Return data indices whose cumulative-priority interval contains each target."""
        idx = np.ones(len(targets), dtype=np.int64)
        t = targets.astype(np.float64).copy()
        while idx[0] < self.leaves:
            left = 2 * idx
            go_left = t <= self.tree[left]
            t = np.where(go_left, t, t - self.tree[left])
            idx = np.where(go_left, left, left + 1)
        return idx - self.leaves


class PrioritizedReplayBuffer(ReplayBuffer):
    """Stores p_i = (|delta_i| + eps)^alpha. New transitions receive the current max priority.

    Sampling is stratified (one draw per equal-mass segment). IS weights w_i = (N * P(i))^-beta are
    normalised by the maximum weight *within the sampled batch*.
    """

    def __init__(self, capacity: int, obs_dim: int, alpha: float = 0.6, eps: float = 1e-6):
        super().__init__(capacity, obs_dim)
        self.alpha, self.eps = alpha, eps
        self.sum_tree = SumTree(capacity)
        self.max_priority = 1.0

    def add(self, *args, **kwargs) -> int:
        i = super().add(*args, **kwargs)
        self.sum_tree.set(np.array([i]), np.array([self.max_priority]))
        return i

    def sample(self, batch_size: int, rng: np.random.Generator, beta: Optional[float] = None) -> Batch:
        if self.size < 1:
            raise RuntimeError("cannot sample from an empty replay buffer")
        beta = 0.4 if beta is None else beta
        total = self.sum_tree.total
        seg = total / batch_size
        targets = (np.arange(batch_size) + rng.random(batch_size)) * seg
        idx = self.sum_tree.find(targets)
        pri = self.sum_tree.get(idx)
        bad = (idx >= self.size) | (pri <= 0.0)  # float round-off at segment edges
        if bad.any():
            idx = idx.copy()
            idx[bad] = rng.integers(0, self.size, size=int(bad.sum()))
            pri = self.sum_tree.get(idx)
        probs = pri / total
        w = (self.size * probs) ** (-beta)
        w = w / w.max()
        return self._gather(idx, w)

    def update_priorities(self, indices: np.ndarray, priorities: np.ndarray) -> None:
        p = (np.abs(np.asarray(priorities, np.float64)) + self.eps) ** self.alpha
        self.sum_tree.set(np.asarray(indices), p)
        self.max_priority = max(self.max_priority, float(p.max()))

    def state_dict(self) -> Dict[str, Any]:
        d = super().state_dict()
        d.update(tree=self.sum_tree.tree.copy(), max_priority=self.max_priority)
        return d

    def load_state_dict(self, d: Dict[str, Any]) -> None:
        super().load_state_dict(d)
        self.sum_tree.tree[:] = d["tree"]
        self.max_priority = float(d["max_priority"])
