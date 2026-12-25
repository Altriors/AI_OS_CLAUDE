"""Environment factory for the four formal benchmark environments (+ registered extras)."""
from __future__ import annotations

from typing import Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ..config import ConfigError, EnvCfg
from .maze import MazeEnv, MazeSpec, MazeV2Env, load_layout
from .registry import EnvSpec, get_env_spec, register_env, unregister_env
from .wrappers import ObsScaleWrapper, SuccessInfoWrapper

__all__ = ["make_env", "env_dims", "render_frame", "MazeV2Env", "MazeEnv", "MazeSpec", "load_layout", "register_env", "unregister_env", "get_env_spec"]


def make_env(cfg: EnvCfg, render_mode: Optional[str] = None) -> gym.Env:
    """Create the wrapped environment. ``render_mode='rgb_array'`` enables off-screen frames (dashboard / video recording)."""
    try:
        spec = get_env_spec(cfg.name)
    except KeyError as exc:
        raise ConfigError(str(exc)) from None
    env = spec.factory(cfg, render_mode)
    if cfg.obs_scaling == "bounds":
        env = ObsScaleWrapper(env)
    return SuccessInfoWrapper(env, cfg.success.criterion, cfg.success.return_threshold, track_landing=spec.track_landing)


def render_frame(env: gym.Env) -> np.ndarray:
    """RGB frame (H, W, 3) uint8 of the CURRENT environment state (env must have been made with render_mode='rgb_array')."""
    frame = env.render()
    if not isinstance(frame, np.ndarray):
        raise RuntimeError("environment was not created with render_mode='rgb_array'")
    return frame


def env_dims(env: gym.Env) -> Tuple[int, int]:
    """Validate (1-D Box observations, Discrete actions) and return (obs_dim, n_actions)."""
    osp, asp = env.observation_space, env.action_space
    if not (isinstance(osp, spaces.Box) and len(osp.shape) == 1):
        raise ConfigError(f"Only 1-D Box observation spaces are supported, got {osp}")
    if not isinstance(asp, spaces.Discrete):
        raise ConfigError(f"Only Discrete action spaces are supported, got {asp}")
    return int(osp.shape[0]), int(asp.n)
