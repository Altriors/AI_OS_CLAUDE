"""Agent factory."""
from __future__ import annotations

from ..config import Config, ConfigError
from ..variants import VARIANTS
from .base import BaseAgent
from .dqn import DQNAgent, DoubleDQNAgent, HQDQNAgent
from .rainbow import RainbowAgent

def _agent_class(algo: str):
    if algo == "rainbow":
        return RainbowAgent
    return {"double_dqn": DoubleDQNAgent, "hqdqn": HQDQNAgent}.get(algo, DQNAgent)  # every other variant: the configurable DQNAgent


def build_agent(cfg: Config, obs_dim: int, n_actions: int, device: str = "cpu") -> BaseAgent:
    if cfg.agent.algo not in VARIANTS:
        raise ConfigError(f"Unknown algo '{cfg.agent.algo}'")
    return _agent_class(cfg.agent.algo)(cfg, obs_dim, n_actions, device)
