"""Train ONE (algorithm, environment, seed) run.  Example:
    python scripts/train.py --algo dqn --env cartpole --seed 1000
Add --resume to continue an interrupted run, --overwrite to discard a finished/partial run of the SAME directory.
"""
import _bootstrap  # noqa: F401
import argparse
import sys

from uhqdqn.config import ACTIVE_ALGOS, KINDS, ConfigError, all_env_slugs, build_config, run_dir_for
from uhqdqn.io_utils import RunLockedError
from uhqdqn.training import AuthorizationError, RunExistsError, Trainer


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algo", required=True, choices=ACTIVE_ALGOS)
    p.add_argument("--env", required=True, choices=list(all_env_slugs()), help="environment slug")
    p.add_argument("--seed", type=int, default=1000, help="seed (default 1000; formal seeds are reserved)")
    p.add_argument("--kind", default="dev", choices=KINDS, help="dev (default) | pilot | formal (needs --authorize-formal)")
    p.add_argument("--name", default=None, help="experiment name (output sub-directory); default = kind")
    p.add_argument("--arm", default=None, help="ablation arm name (adds a run-directory component)")
    p.add_argument("--output-root", default=None, help="output root directory (default: outputs)")
    p.add_argument("--total-steps", type=int, default=None, help="shortcut for --set train.total_steps=N")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="config override, e.g. agent.lr=0.0005 (repeatable)")
    p.add_argument("--resume", action="store_true", help="resume training from checkpoints/last.pt")
    p.add_argument("--overwrite", action="store_true", help="DELETE the existing run directory (only this run) and start over")
    p.add_argument("--break-lock", action="store_true", help="remove a stale lock left by a crashed process")
    p.add_argument("--authorize-formal", action="store_true", help="explicit authorization required for kind=formal")
    p.add_argument("--quiet", action="store_true")
    a = p.parse_args()
    sets = list(a.set) + ([f"train.total_steps={a.total_steps}"] if a.total_steps else [])
    spec = {"experiment": {k: v for k, v in (("output_root", a.output_root), ("arm", a.arm)) if v}} if (a.output_root or a.arm) else None
    try:
        cfg = build_config(a.algo, a.env, seed=a.seed, kind=a.kind, name=a.name, spec_overrides=spec, set_overrides=sets)
        print(f"Run directory: {run_dir_for(cfg)}")
        m = Trainer(cfg, resume=a.resume, overwrite=a.overwrite, break_lock=a.break_lock,
                    authorize_formal=a.authorize_formal, verbose=not a.quiet).run()
    except (ConfigError, AuthorizationError, RunExistsError, RunLockedError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Interrupted. Resume with the same command plus --resume.", file=sys.stderr)
        return 130
    print(f"Done: status={m['status']} steps={m['env_steps']} runtime={m['runtime_seconds']['total']}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
