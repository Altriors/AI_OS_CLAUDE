"""Train a model with the REAL pipeline and register it as a PRETRAINED demo checkpoint (demo_models/).

  python scripts/make_demo_models.py --algo hqdqn --env cartpole --seed 2000
  python scripts/make_demo_models.py --algo rainbow --env cartpole --seed 2000 --steps 50000

Honesty rules enforced here:
  * the exported checkpoint is ALWAYS the final ('last') checkpoint of one training run (no best-checkpoint selection);
  * it is evaluated AFTER export, by loading the exported file, on a dedicated seed stream ('demo_export_eval');
  * every attempt stays registered with its attempt index (a retrained model never silently replaces an earlier one);
  * seed, budget, training time, parameters, software versions and checksums are recorded; failures to learn are recorded as they are.
"""
import _bootstrap  # noqa: F401
import argparse
import json
import shutil
import sys
import time

from uhqdqn.agents import build_agent
from uhqdqn.checkpoint import load_checkpoint, model_payload, save_checkpoint
from uhqdqn.config import ACTIVE_ALGOS, ConfigError, all_env_slugs, build_config, reserved_formal_seeds, run_dir_for
from uhqdqn.demo import paths
from uhqdqn.demo.registry import load_checkpoint_agent
from uhqdqn.demo.session import evaluate_with_timing
from uhqdqn.envs import env_dims, make_env
from uhqdqn.io_utils import atomic_write_json, sha256_file, software_info
from uhqdqn.metrics import read_csv_rows
from uhqdqn.seeding import derive_seed
from uhqdqn.training import Trainer


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algo", required=True, choices=ACTIVE_ALGOS)
    p.add_argument("--env", required=True, choices=list(all_env_slugs()))
    p.add_argument("--seed", type=int, default=2000, help="dev seed (formal seeds are reserved)")
    p.add_argument("--steps", type=int, default=None, help="training budget (default: the environment's configured budget)")
    p.add_argument("--eval-episodes", type=int, default=50)
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--notes", default="")
    p.add_argument("--overwrite-run", action="store_true", help="discard an existing training run directory for this id")
    a = p.parse_args()
    if a.seed in reserved_formal_seeds():
        print(f"ERROR: seed {a.seed} is reserved for the formal benchmark", file=sys.stderr)
        return 2
    sets = list(a.set) + ([f"train.total_steps={a.steps}"] if a.steps else [])
    build_root = paths.PROJECT_ROOT / "demo_build"
    try:
        cfg = build_config(a.algo, a.env, seed=a.seed, kind="dev", name="demo_build", spec_overrides={"experiment": {"output_root": str(build_root)}}, set_overrides=sets)
    except ConfigError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    model_id = f"{a.env}_{a.algo}_s{a.seed}"
    manifest_path = paths.DEMO_MODELS_DIR / "manifest.json"
    paths.DEMO_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"schema_version": 1, "models": []}
    if any(m["id"] == model_id for m in data["models"]):
        print(f"ERROR: '{model_id}' is already registered. Use another --seed for a new attempt (earlier attempts are never replaced).", file=sys.stderr)
        return 2
    print(f"Training {model_id}: {cfg.train.total_steps} steps (real pipeline) ...", flush=True)
    t0 = time.time()
    m = Trainer(cfg, overwrite=a.overwrite_run, verbose=True).run()
    rd = run_dir_for(cfg)
    last = load_checkpoint(rd / "checkpoints" / "last.pt")
    env = make_env(cfg.env)
    ag = build_agent(cfg, *env_dims(env))
    ag.load_model_state_dict({"online": last["agent"]["online"]})
    out = paths.DEMO_MODELS_DIR / f"{model_id}.pt"
    save_checkpoint(out, model_payload(cfg, ag, {"export": "final (last) checkpoint of a single training run", "global_step": m["env_steps"], "demo_model_id": model_id}))
    cfg2, agent2, slug, _ = load_checkpoint_agent(out, expect_env=a.env, expect_algo=a.algo)  # evaluate the EXPORTED FILE
    seeds = [derive_seed(a.seed, "demo_export_eval", i) for i in range(a.eval_episodes)]
    ev = evaluate_with_timing(agent2, make_env(cfg2.env), seeds)
    prov = paths.DEMO_MODELS_DIR / "provenance" / model_id
    prov.mkdir(parents=True, exist_ok=True)
    for f in ("run_manifest.json", "config.yaml", "eval.csv", "episodes.csv", "train_log.csv", "final_eval.json"):
        if (rd / f).exists():
            shutil.copy2(rd / f, prov / f)
    curve = [{"step": int(float(r["global_step"])), "mean_return": float(r["mean_return"]), "success_rate": float(r["success_rate"])} for r in read_csv_rows(rd / "eval.csv")]
    attempt = sum(1 for x in data["models"] if x["algo"] == a.algo and x["env"] == a.env) + 1
    entry = {
        "id": model_id, "algo": a.algo, "env": a.env, "seed": a.seed, "total_steps": m["env_steps"], "checkpoint": out.name, "checkpoint_sha256": sha256_file(out),
        "train_seconds": (m.get("runtime_seconds") or {}).get("train"), "wall_seconds_total": time.time() - t0, "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "n_parameters": m.get("n_parameters"), "n_quantum_parameters": m.get("n_quantum_parameters"), "config_hash": m.get("config_hash"),
        "selection": "final (last) checkpoint of one training run; no best-checkpoint selection", "attempts": attempt, "notes": a.notes,
        "eval": {"seed_stream": "demo_export_eval", "episodes": a.eval_episodes, "mean_return": ev["mean_return"], "std_return": ev["std_return"],
                 "success_rate": ev["success_rate"], "mean_length": ev["mean_length"], "infer_ms_mean": ev["infer_ms_mean"], "returns": ev["returns"]},
        "curve": curve, "software": software_info(), "audit": m.get("audit"),
    }
    data["models"].append(entry)
    atomic_write_json(manifest_path, data)
    print(f"\nREGISTERED {model_id} (attempt {attempt} for {a.algo}/{a.env}): mean_return={ev['mean_return']:.2f} +- {ev['std_return']:.2f}, "
          f"success_rate={ev['success_rate']:.2f} over {a.eval_episodes} episodes; trained {entry['train_seconds']:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
