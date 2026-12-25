"""Non-training validation: dependency versions, all 16 configs, 4 environments, model/quantum sanity checks."""
import _bootstrap  # noqa: F401
import itertools
import sys

import numpy as np
import torch

from uhqdqn.agents import build_agent
from uhqdqn.config import ALGOS, ENV_SLUGS, build_config, reserved_formal_seeds
from uhqdqn.envs import env_dims, make_env
from uhqdqn.io_utils import software_info


def main() -> int:
    ok = True
    print("Software:", software_info())
    for algo, env in itertools.product(ALGOS, ENV_SLUGS):
        try:
            cfg = build_config(algo, env, set_overrides=["agent.learning_starts=64", "agent.batch_size=32"])
            e = make_env(cfg.env)
            obs_dim, n_act = env_dims(e)
            obs, _ = e.reset(seed=0)
            ag = build_agent(cfg, obs_dim, n_act)
            a = ag.greedy_action(obs)
            e.step(a)
            print(f"[ok] {algo:10s} {env:12s} obs_dim={obs_dim} actions={n_act} params={ag.n_parameters()}")
        except Exception as exc:
            ok = False
            print(f"[FAIL] {algo} {env}: {type(exc).__name__}: {exc}")
    # quantum participation + gradient flow
    cfg = build_config("hqdqn", "cartpole")
    ag = build_agent(cfg, 4, 2)
    x = torch.randn(8, 4)
    ag.online.q_values(x).sum().backward()
    g = ag.online.quantum.q_weights.grad
    q_ok = g is not None and float(g.abs().sum()) > 0
    print(f"[{'ok' if q_ok else 'FAIL'}] gradient reaches trainable quantum circuit parameters: shape={tuple(g.shape)}")
    ok &= q_ok
    print("Reserved formal seeds:", reserved_formal_seeds())
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
