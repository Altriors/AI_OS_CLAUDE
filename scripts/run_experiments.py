"""Run a pilot or formal experiment matrix defined in configs/experiments/*.yaml (sequentially).

  python scripts/run_experiments.py --spec configs/experiments/pilot.yaml --dry-run
  python scripts/run_experiments.py --spec configs/experiments/pilot_ablation.yaml --tier core --dry-run
  python scripts/run_experiments.py --spec configs/experiments/formal.yaml --authorize-formal --envs cartpole --algos dqn --seeds 0

Specs either list `algorithms` (one run per algorithm), or `arms` (named configurations of an algorithm, e.g. different qubit counts;
each arm gets its own run directory). `tiers` select subsets of arms. Completed runs are skipped; interrupted runs need --resume.
"""
import _bootstrap  # noqa: F401
import argparse
import sys
from pathlib import Path

from uhqdqn.config import (config_hash, ACTIVE_ALGOS, ENV_SLUGS, KINDS, ConfigError, all_env_slugs, build_config, load_yaml, reserved_formal_seeds,
                           run_dir_for)
from uhqdqn.io_utils import RunLockedError, read_manifest
from uhqdqn.training import AuthorizationError, RunExistsError, Trainer


def plan_runs(spec: dict, envs, seeds, algos, arms, tier):
    """Return a list of (env, seed, arm_dict) where arm_dict has keys name (or None), algo, set (list[str])."""
    ex = spec.get("experiment", {})
    if spec.get("arms"):
        table = {a["name"]: a for a in spec["arms"]}
        if len(table) != len(spec["arms"]):
            raise ConfigError("duplicate arm names in spec")
        names = list(table)
        if tier:
            tiers = ex.get("tiers", {})
            if tier not in tiers:
                raise ConfigError(f"unknown tier '{tier}'. Available: {sorted(tiers)}")
            names = [n for n in tiers[tier] if n in table]
        if arms:
            unknown = set(arms) - set(table)
            if unknown:
                raise ConfigError(f"unknown arms {sorted(unknown)}")
            names = [n for n in names if n in arms]
        picked = [table[n] for n in names if not algos or table[n]["algo"] in algos]
        return [(e, s, {"name": a["name"], "algo": a["algo"], "set": list(a.get("set", [])) + list((a.get("per_env") or {}).get(e, []))})
                for e in envs for s in seeds for a in picked]
    chosen = algos or ex.get("algorithms", ["dqn", "double_dqn", "hqdqn", "rainbow"])
    return [(e, s, {"name": None, "algo": al, "set": []}) for e in envs for s in seeds for al in chosen]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--spec", required=True, help="experiment spec YAML")
    p.add_argument("--algos", nargs="*", choices=ACTIVE_ALGOS)
    p.add_argument("--arms", nargs="*", help="only these arms (specs with `arms`)")
    p.add_argument("--tier", default=None, help="named subset of arms defined in the spec")
    p.add_argument("--envs", nargs="*", choices=list(all_env_slugs()))
    p.add_argument("--seeds", nargs="*", type=int)
    p.add_argument("--output-root", default=None)
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--resume", action="store_true", help="resume interrupted runs found in the output tree")
    p.add_argument("--break-lock", action="store_true")
    p.add_argument("--authorize-formal", action="store_true", help="REQUIRED for formal specs (explicit user authorization)")
    p.add_argument("--dry-run", action="store_true", help="list the runs and exit")
    a = p.parse_args()

    spec = load_yaml(Path(a.spec))
    ex = spec.get("experiment", {})
    kind, name = ex.get("kind"), ex.get("name")
    if kind not in KINDS or kind == "dev" or not name:
        print("ERROR: spec needs experiment.kind in {pilot, formal} and experiment.name", file=sys.stderr)
        return 2
    seeds = a.seeds if a.seeds is not None else [int(s) for s in ex.get("seeds", [])]
    envs = a.envs or ex.get("environments", list(ENV_SLUGS))
    reserved = set(reserved_formal_seeds())
    if kind != "formal" and set(seeds) & reserved and not (kind == "pilot" and str(name).startswith("ablation_")):
        print(f"ERROR: seeds {sorted(set(seeds) & reserved)} are reserved for the formal benchmark", file=sys.stderr)
        return 2
    if kind == "formal" and not a.authorize_formal and not a.dry_run:
        print("ERROR: formal runs require explicit authorization. Re-run with --authorize-formal ONLY after you have approved them.", file=sys.stderr)
        return 2
    overrides = dict(spec.get("overrides") or {})
    if a.output_root:
        overrides.setdefault("experiment", {})["output_root"] = a.output_root
    try:
        plan = plan_runs(spec, envs, seeds, a.algos, a.arms, a.tier)
    except ConfigError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(f"{kind} experiment '{name}': {len(plan)} run(s)")
    failures = 0
    for e, s, arm in plan:
        ov = {**overrides, "experiment": {**overrides.get("experiment", {}), **({"arm": arm["name"]} if arm["name"] else {})}}
        try:
            cfg = build_config(arm["algo"], e, seed=s, kind=kind, name=name, spec_overrides=ov, set_overrides=arm["set"] + a.set)
        except ConfigError as exc:
            print(f"ERROR building config for {arm['name'] or arm['algo']}/{e}/seed {s}: {exc}", file=sys.stderr)
            return 2
        rd = run_dir_for(cfg)
        m = read_manifest(rd)
        status = m.get("status") if m else "new"
        if m and m.get("config_hash") and m["config_hash"] != config_hash(cfg):
            # e.g. a historical NoisyNet-only Rainbow run sitting where the canonical epsilon-greedy Rainbow belongs: never skip it as "completed", never overwrite it
            print(f" - {(arm['name'] or arm['algo']):26s} {e:12s} seed {s:<5d} [CONFIG MISMATCH] -> {rd}")
            print("   REFUSED: this directory holds a run produced with a DIFFERENT configuration (historical result). Archive it first "
                  "(scripts/archive_noisynet_rainbow.ps1); results are never overwritten or relabelled.", file=sys.stderr)
            failures += 1
            continue
        print(f" - {(arm['name'] or arm['algo']):26s} {e:12s} seed {s:<5d} [{status}] -> {rd}")
        if a.dry_run or status == "completed":
            continue
        try:
            Trainer(cfg, resume=a.resume, break_lock=a.break_lock, authorize_formal=a.authorize_formal).run()
        except (AuthorizationError, RunExistsError, RunLockedError) as exc:
            print(f"   SKIPPED: {exc}", file=sys.stderr)
            failures += 1
        except KeyboardInterrupt:
            print("Interrupted; re-run the same command with --resume to continue.", file=sys.stderr)
            return 130
        except Exception as exc:  # keep going; failure is recorded in that run's manifest
            print(f"   FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
            failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
