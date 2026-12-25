"""N-step return accumulation that never crosses episode boundaries."""
from __future__ import annotations

from collections import deque
from typing import Deque, List, Tuple

import numpy as np

# (obs, action, n_step_return, next_obs, terminated, bootstrap_discount)
NStepTransition = Tuple[np.ndarray, int, float, np.ndarray, bool, float]


class NStepAccumulator:
    """Turns single-step transitions into n-step transitions.

    * Emitted reward R = sum_{i<k} gamma^i r_i with k <= n the actual window length.
    * ``bootstrap_discount`` = gamma^k; the learner bootstraps with  R + discount*(1-terminated)*V(next_obs).
    * At episode end (terminated OR truncated) all pending shorter windows are flushed, so no window ever
      spans two episodes. After *termination* windows carry terminated=True (no bootstrap); after
      *truncation* they carry terminated=False with the true final observation (bootstrap continues).
    """

    def __init__(self, n: int, gamma: float):
        assert n >= 1
        self.n, self.gamma = n, gamma
        self._q: Deque[Tuple[np.ndarray, int, float]] = deque()

    def clear(self) -> None:
        self._q.clear()

    def __len__(self) -> int:
        return len(self._q)

    def _window(self, start: int, next_obs, terminated: bool) -> NStepTransition:
        items = list(self._q)[start:]
        ret = 0.0
        for i, (_, _, r) in enumerate(items):
            ret += (self.gamma**i) * r
        o0, a0, _ = items[0]
        return (o0, a0, ret, next_obs, terminated, self.gamma ** len(items))

    def push(self, obs, action, reward, next_obs, terminated: bool, truncated: bool) -> List[NStepTransition]:
        self._q.append((obs, int(action), float(reward)))
        out: List[NStepTransition] = []
        if terminated or truncated:
            for j in range(len(self._q)):
                out.append(self._window(j, next_obs, bool(terminated)))
            self._q.clear()
        elif len(self._q) == self.n:
            out.append(self._window(0, next_obs, False))
            self._q.popleft()
        return out
