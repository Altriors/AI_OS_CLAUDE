"""Estimate wall-clock cost of an experiment spec on THIS machine by timing real agent updates (no training is run).

  python scripts/estimate_cost.py --spec configs/experiments/pilot_ablation.yaml --tier core
  python scripts/estimate_cost.py --spec configs/experiments/formal_ablation.yaml --tier full --seeds 0 1 2

Per-run estimate = total_steps x (measured update time x updates/step + measured action time + 0.05 ms env step) x 1.10 (evaluation overhead).
It is an estimate: timing varies with CPU load, and learning curves can make episodes longer or shorter.
"""
import _bootstrap  # noqa: F401
import argparse
import sys
import time
from pathlib import Path

import numpy as np

from run_experiments import plan_runs
from uhqdqn.agents import build_agent
from uhqdqn.config import ENV_SLUGS, all_env_slugs, build_config, load_yaml
from uhqdqn.envs import env_dims, make_env


def time_arm(algo, env, sets, overrides):
    cfg = build_config(algo, env, seed=1000, kind="dev", spec_overrides=overrides, set_overrides=sets)
    e = make_env(cfg.env)
    od, na = env_dims(e)
    ag = build_agent(cfg, od, na)
    rng = np.random.default_rng(0)
    for _ in range(max(cfg.agent.batch_size * 2, 200)):
        ag.observe(rng.normal(size=od).astype(np.float32), int(rng.integers(na)), 0.0, rng.normal(size=od).astype(np.float32), False, False)
    saved = cfg.agent.learning_starts
    ag.cfg.agent.learning_starts = ag.cfg.agent.batch_size  # allow timing updates with the small buffer
    for _ in range(3):
        ag.update()
    t = time.perf_counter(); n = 15
    for _ in range(n):
        ag.update()
    upd = (time.perf_counter() - t) / n * 1000
    obs = np.zeros(od, np.float32)
    t = time.perf_counter()
    for _ in range(40):
        ag.greedy_action(obs)  # real network forward (select_action would return random actions at epsilon=1)
    act = (time.perf_counter() - t) / 40 * 1000
    ag.cfg.agent.learning_starts = saved
    return cfg, upd, act


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--spec", required=True)
    p.add_argument("--tier", default=None)
    p.add_argument("--arms", nargs="*")
    p.add_argument("--envs", nargs="*", choices=list(all_env_slugs()))
    p.add_argument("--seeds", nargs="*", type=int)
    a = p.parse_args()
    spec = load_yaml(Path(a.spec))
    ex = spec.get("experiment", {})
    seeds = a.seeds if a.seeds is not None else ex.get("seeds", [])
    envs = a.envs or ex.get("environments", list(ENV_SLUGS))
    plan = plan_runs(spec, envs, [0], None, a.arms, a.tier)  # one seed to enumerate (env, arm)
    overrides = dict(spec.get("overrides") or {})
    total = 0.0
    print(f"{'env':12s} {'arm':26s} {'steps':>8s} {'upd ms':>8s} {'act ms':>7s} {'h/run':>7s} {'runs':>5s} {'hours':>8s}")
    for e, _, arm in plan:
        cfg, upd, act = time_arm(arm["algo"], e, arm["set"], overrides)
        a_ = cfg.agent
        per_step = upd * (a_.gradient_steps / a_.train_freq) + act + 0.05
        hrs = cfg.train.total_steps * per_step * 1.10 / 3.6e6
        total += hrs * len(seeds)
        print(f"{e:12s} {(arm['name'] or arm['algo']):26s} {cfg.train.total_steps:8d} {upd:8.1f} {act:7.2f} {hrs:7.2f} {len(seeds):5d} {hrs * len(seeds):8.2f}")
    print(f"\nTOTAL estimated sequential wall-clock: {total:.1f} h for {len(seeds)} seed(s) on this machine "
          f"(split across terminals with --envs/--arms/--seeds to use more cores).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
