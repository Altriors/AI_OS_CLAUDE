"""Shared test helpers. All budgets are tiny: nothing here trains a model for any meaningful length."""
import numpy as np

from uhqdqn.agents import build_agent
from uhqdqn.config import build_config
from uhqdqn.envs import env_dims, make_env

OBS_ACT = {"cartpole": (4, 2), "lunarlander": (8, 4), "maze_v2": (8, 4), "mountaincar": (2, 3)}


def tiny_cfg(algo="dqn", env="cartpole", output_root=None, seed=1000, kind="dev", **extra_sets):
    sets = [
        "agent.learning_starts=32", "agent.batch_size=16", "agent.buffer_capacity=500", "agent.hidden_sizes=[16,16]",
        "train.total_steps=120", "train.eval_interval=60", "train.checkpoint_interval=60", "train.log_interval=40",
        "evaluation.episodes=1", "evaluation.final_episodes=2", "agent.target_update.interval=10", "agent.epsilon_decay_steps=100",
    ]
    if env in ("lunarlander", "mountaincar"):
        sets.append("env.max_episode_steps=40")
    sets += [f"{k.replace('__', '.')}={v}" for k, v in extra_sets.items()]
    spec = {"experiment": {"output_root": str(output_root)}} if output_root else None
    return build_config(algo, env, seed=seed, kind=kind, spec_overrides=spec, set_overrides=sets)


def make_agent(algo="dqn", env="cartpole", **kw):
    cfg = tiny_cfg(algo, env, **kw)
    e = make_env(cfg.env)
    od, na = env_dims(e)
    return cfg, build_agent(cfg, od, na), e


def fill_buffer(agent, n=64, seed=0, terminal_prob=0.1):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        o = rng.normal(size=agent.obs_dim).astype(np.float32)
        o2 = rng.normal(size=agent.obs_dim).astype(np.float32)
        agent.observe(o, int(rng.integers(agent.n_actions)), float(rng.normal()), o2, bool(rng.random() < terminal_prob), False)
