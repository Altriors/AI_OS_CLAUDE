"""Environment registry. The four FORMAL benchmark environments are pinned in ``config.ENV_SLUGS`` (a test enforces
this); additional environments can be registered for experiments/demos without touching the agents or the trainer."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, Dict, Optional

import gymnasium as gym

from ..config import ENV_SLUGS, EXTRA_ENVS, EnvCfg
from .maze import MazeV2Env, load_layout

EnvFactory = Callable[[EnvCfg, Optional[str]], gym.Env]


@dataclass(frozen=True)
class EnvSpec:
    slug: str
    name: str
    factory: EnvFactory
    track_landing: bool = False
    formal: bool = False


_REGISTRY: Dict[str, EnvSpec] = {}  # keyed by env NAME


def register_env(slug: str, name: str, factory: EnvFactory, track_landing: bool = False) -> EnvSpec:
    """Register an additional (non-formal) environment. It also needs ``configs/envs/<slug>.yaml``."""
    if slug in ENV_SLUGS or name in ENV_SLUGS.values():
        raise ValueError("the four formal benchmark environments cannot be replaced")
    if name in _REGISTRY:
        raise ValueError(f"environment '{name}' is already registered")
    spec = EnvSpec(slug, name, factory, track_landing, formal=False)
    _REGISTRY[name] = spec
    EXTRA_ENVS[slug] = name
    return spec


def unregister_env(name: str) -> None:  # used by tests
    spec = _REGISTRY.pop(name, None)
    if spec and not spec.formal:
        EXTRA_ENVS.pop(spec.slug, None)


def get_env_spec(name: str) -> EnvSpec:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(f"environment '{name}' is not registered") from None


def _gym_factory(name: str) -> EnvFactory:
    def make(cfg: EnvCfg, render_mode: Optional[str]) -> gym.Env:
        kwargs = {} if cfg.max_episode_steps is None else {"max_episode_steps": cfg.max_episode_steps}
        if render_mode:
            kwargs["render_mode"] = render_mode
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # off-screen rendering only; never opens a window
        try:
            return gym.make(name, **kwargs)
        except Exception as exc:  # e.g. missing Box2D / pygame
            hint = " Install with: pip install \"gymnasium[box2d]\"" if name == "LunarLander-v3" else (
                " Rendering needs pygame: pip install pygame" if render_mode else "")
            raise RuntimeError(f"Could not create '{name}': {exc}.{hint}") from exc
    return make


def _maze_v2_factory(cfg: EnvCfg, render_mode: Optional[str]) -> gym.Env:
    m = cfg.maze
    layout = load_layout(m.layout_file) if m.layout_file else None
    return MazeV2Env(m.step_penalty, m.bump_penalty, m.goal_reward, max_episode_steps=cfg.max_episode_steps, render_mode=render_mode, layout=layout)


for _slug, _name in ENV_SLUGS.items():
    _REGISTRY[_name] = EnvSpec(_slug, _name, _maze_v2_factory if _name == "Maze V2" else _gym_factory(_name),
                               track_landing=(_name == "LunarLander-v3"), formal=True)
