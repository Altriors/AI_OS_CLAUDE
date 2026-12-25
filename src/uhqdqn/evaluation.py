"""Evaluation loop. Never modifies training state: global RNGs are restored, the agent is put in eval mode
(noise off, no exploration, no replay writes, no counters touched) and a separate environment instance is used."""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from .agents.base import BaseAgent
from .seeding import preserve_rng_state


def evaluate_agent(agent: BaseAgent, env, seeds: Sequence[int], epsilon: float = 0.0, eps_seed: int = 0) -> Dict[str, object]:
    """Run one episode per seed. ``epsilon`` > 0 adds epsilon-random actions drawn from a private generator."""
    eps_rng = np.random.default_rng(eps_seed)
    n_actions = env.action_space.n
    returns: List[float] = []
    lengths: List[int] = []
    successes: List[bool] = []
    landed: List[bool] = []
    with preserve_rng_state(), agent.eval_mode():
        for s in seeds:
            obs, _ = env.reset(seed=int(s))
            done, info = False, {}
            while not done:
                if epsilon > 0.0 and eps_rng.random() < epsilon:
                    a = int(eps_rng.integers(n_actions))
                else:
                    a = agent.greedy_action(obs)
                obs, _, term, trunc, info = env.step(a)
                done = bool(term or trunc)
            returns.append(float(info["episode_return"]))
            lengths.append(int(info["episode_length"]))
            successes.append(bool(info["is_success"]))
            if "landed" in info:
                landed.append(bool(info["landed"]))
    out: Dict[str, object] = {
        "seeds": [int(s) for s in seeds], "returns": returns, "lengths": lengths, "success": successes,
        "mean_return": float(np.mean(returns)), "std_return": float(np.std(returns)),
        "success_rate": float(np.mean(successes)), "mean_length": float(np.mean(lengths)),
    }
    if landed:
        out["landed"] = landed
        out["landed_rate"] = float(np.mean(landed))
    return out
