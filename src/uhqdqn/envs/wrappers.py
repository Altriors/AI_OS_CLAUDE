"""Environment wrappers: observation scaling and uniform success / episode-statistics info."""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class ObsScaleWrapper(gym.ObservationWrapper):
    """Affinely map a bounded Box observation to [-1, 1] using the space's own bounds."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        sp = env.observation_space
        if not (np.all(np.isfinite(sp.low)) and np.all(np.isfinite(sp.high))):
            raise ValueError("obs_scaling='bounds' requires finite observation bounds (not valid for this env)")
        self._low, self._span = sp.low.astype(np.float64), (sp.high - sp.low).astype(np.float64)
        self.observation_space = spaces.Box(-1.0, 1.0, shape=sp.shape, dtype=np.float32)

    def observation(self, obs):
        return (2.0 * (obs - self._low) / self._span - 1.0).astype(np.float32)


class SuccessInfoWrapper(gym.Wrapper):
    """On the final step of every episode add info['is_success'], 'episode_return', 'episode_length'.

    criterion='terminated'       -> success iff the episode terminated (not truncated) [Maze, MountainCar goal]
    criterion='return_threshold' -> success iff episode return >= threshold              [CartPole, LunarLander]
    track_landing=True (LunarLander) additionally sets info['landed'] = terminated with final reward +100,
    i.e. the lander came to rest (Gymnasium overwrites the final reward with +100 on rest, -100 on crash).
    """

    def __init__(self, env, criterion: str, return_threshold=None, track_landing: bool = False):
        super().__init__(env)
        self.criterion, self.threshold, self.track_landing = criterion, return_threshold, track_landing
        self._ret, self._len = 0.0, 0

    def reset(self, **kwargs):
        self._ret, self._len = 0.0, 0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        self._ret += float(r)
        self._len += 1
        if term or trunc:
            if self.criterion == "terminated":
                success = bool(term) and not bool(trunc)
            else:
                success = self._ret >= self.threshold
            info = dict(info)
            info.update(is_success=bool(success), episode_return=self._ret, episode_length=self._len)
            if self.track_landing:
                info["landed"] = bool(term and r >= 100.0 - 1e-6)
        return obs, r, term, trunc, info
