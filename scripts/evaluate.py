"""Evaluate a saved checkpoint (last.pt or best.pt). This only EVALUATES; it never resumes or alters training.
    python scripts/evaluate.py --checkpoint outputs/dev/dev/cartpole/dqn/seed_1000/checkpoints/best.pt --episodes 50
"""
import _bootstrap  # noqa: F401
import argparse
import json
import sys
from pathlib import Path

from uhqdqn.agents import build_agent
from uhqdqn.checkpoint import CheckpointError, load_checkpoint
from uhqdqn.config import ConfigError, config_from_dict, validate
from uhqdqn.envs import env_dims, make_env
from uhqdqn.evaluation import evaluate_agent
from uhqdqn.io_utils import atomic_write_json
from uhqdqn.seeding import derive_seed


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--episodes", type=int, default=30)
    p.add_argument("--seed-stream", default="post_eval", help="named evaluation seed stream (default 'post_eval')")
    p.add_argument("--epsilon", type=float, default=None, help="override evaluation epsilon (default: from checkpoint config)")
    p.add_argument("--out", default=None, help="optional JSON output path (written atomically)")
    a = p.parse_args()
    try:
        payload = load_checkpoint(Path(a.checkpoint))
        cfg = validate(config_from_dict(payload["config"]))
        env = make_env(cfg.env)
        agent = build_agent(cfg, *env_dims(env))
        agent.load_model_state_dict({"online": payload["agent"]["online"]} if payload["kind"] == "full" else payload["model"])
    except (CheckpointError, ConfigError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    seeds = [derive_seed(cfg.experiment.seed, a.seed_stream, i) for i in range(a.episodes)]
    eps = cfg.evaluation.epsilon if a.epsilon is None else a.epsilon
    res = evaluate_agent(agent, env, seeds, eps, eps_seed=derive_seed(cfg.experiment.seed, a.seed_stream + "_eps"))
    res.update(checkpoint=str(a.checkpoint), checkpoint_kind=payload["kind"], algo=cfg.agent.algo, env=cfg.env.name,
               seed_stream=a.seed_stream, epsilon=eps)
    print(json.dumps({k: v for k, v in res.items() if k not in ("returns", "lengths", "success", "landed", "seeds")}, indent=2))
    if a.out:
        atomic_write_json(Path(a.out), res)
        print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
