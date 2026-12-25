"""Parameter counts of every variant on every environment (no training). Also finds a Rainbow width that matches DQN.

  python scripts/param_counts.py
  python scripts/param_counts.py --envs cartpole maze_v2 --csv analysis/param_counts.csv
  python scripts/param_counts.py --match-rainbow
"""
import _bootstrap  # noqa: F401
import argparse
import csv
import sys

from uhqdqn.config import ACTIVE_ALGOS, all_env_slugs, build_config
from uhqdqn.envs import env_dims, make_env
from uhqdqn.models import build_model


def count(algo, env_slug, extra=()):
    cfg = build_config(algo, env_slug, set_overrides=list(extra))
    od, na = env_dims(make_env(cfg.env))
    m = build_model(cfg, od, na)
    tot = sum(p.numel() for p in m.parameters())
    tr = sum(p.numel() for p in m.parameters() if p.requires_grad)
    q = m.quantum_parameter_count() if hasattr(m, "quantum_parameter_count") else 0
    return tot, tr, q


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--envs", nargs="*", default=["cartpole", "maze_v2"], choices=list(all_env_slugs()))
    p.add_argument("--csv", default=None)
    p.add_argument("--match-rainbow", action="store_true", help="search hidden width h ([h,h]) so Rainbow's size is closest to DQN's")
    a = p.parse_args()
    rows = []
    for env in a.envs:
        base = count("dqn", env)[0]
        for algo in ACTIVE_ALGOS:
            tot, tr, q = count(algo, env)
            rows.append(dict(env=env, algo=algo, total=tot, trainable=tr, quantum=q, classical=tot - q, ratio_vs_dqn=round(tot / base, 3)))
    print(f"{'env':12s} {'variant':26s} {'total':>9s} {'trainable':>10s} {'quantum':>8s} {'classical':>10s} {'x DQN':>7s}")
    for r in rows:
        print(f"{r['env']:12s} {r['algo']:26s} {r['total']:9d} {r['trainable']:10d} {r['quantum']:8d} {r['classical']:10d} {r['ratio_vs_dqn']:7.2f}")
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
        print("wrote", a.csv)
    if a.match_rainbow:
        print("\nRainbow width matched to DQN (hidden_sizes=[h,h]):")
        for env in a.envs:
            target = count("dqn", env)[0]
            best = min(range(8, 129), key=lambda h: abs(count("rainbow", env, [f"agent.hidden_sizes=[{h},{h}]"])[0] - target))
            tot = count("rainbow", env, [f"agent.hidden_sizes=[{best},{best}]"])[0]
            print(f"  {env:12s} DQN={target}  rainbow[h={best}]={tot}  ratio={tot / target:.3f}   -> --set agent.hidden_sizes=[{best},{best}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
