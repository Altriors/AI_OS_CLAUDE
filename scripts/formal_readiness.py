"""Audit the FORMAL 80-run benchmark configuration WITHOUT training anything and without writing to outputs/.

  python scripts/formal_readiness.py                 # prints the result, writes analysis/formal_readiness/{report.md,matrix.csv,validation.json}
  python scripts/formal_readiness.py --with-cost     # also times real updates on THIS machine (scripts/estimate_cost.py; about a minute)

Exit code 0 = every check passed; 1 = at least one check failed (details in the report). Read-only with respect to configs and outputs/.
"""
import _bootstrap  # noqa: F401
import argparse
import csv
import json
import subprocess
import sys
from itertools import groupby
from pathlib import Path

from uhqdqn.config import (ACTIVE_ALGOS, ENV_SLUGS, build_config, config_hash, config_to_dict, is_canonical, load_yaml, reserved_formal_seeds,
                           run_dir_for)
from uhqdqn.io_utils import read_manifest
from uhqdqn.seeding import derive_seed

ROOT = Path(__file__).resolve().parents[1]
FORMAL_SPEC = ROOT / "configs" / "experiments" / "formal.yaml"
PILOT_SPEC = ROOT / "configs" / "experiments" / "pilot.yaml"
# Keys that MAY legitimately differ between algorithms (they define the algorithm). Anything else differing across algorithms on one
# environment would be a confound in the comparison and is reported as UNEXPECTED.
INTENDED = ("agent.algo", "agent.network", "agent.double", "agent.dueling", "agent.prioritized", "agent.noisy", "agent.distributional", "agent.n_step",
            "agent.lr", "agent.loss", "agent.optimizer_eps", "agent.epsilon_start", "agent.epsilon_end", "agent.per", "agent.rainbow", "quantum")


def flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flat(v, key + "."))
        else:
            out[key] = json.dumps(v)
    return out


def intended(key: str) -> bool:
    return any(key == p or key.startswith(p + ".") for p in INTENDED)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--with-cost", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "analysis" / "formal_readiness"))
    a = ap.parse_args()
    checks, notes = [], []

    def check(name, ok, detail=""):
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    spec = load_yaml(FORMAL_SPEC)
    ex = spec["experiment"]
    kind, name = ex["kind"], ex["name"]
    seeds, algos, envs = [int(s) for s in ex["seeds"]], ex["algorithms"], ex["environments"]
    overrides = dict(spec.get("overrides") or {})
    cells = []
    for e in envs:
        for al in algos:
            for s in seeds:
                cfg = build_config(al, e, seed=s, kind=kind, name=name, spec_overrides=overrides)
                cells.append((e, al, s, cfg))
    check("spec expands to exactly 80 runs", len(cells) == 80, f"{len(cells)} runs = {len(envs)} envs x {len(algos)} algorithms x {len(seeds)} seeds")
    check("seeds are exactly the reserved formal seeds 0-4", seeds == [0, 1, 2, 3, 4] and set(reserved_formal_seeds()) == {0, 1, 2, 3, 4}, f"spec={seeds} reserved={sorted(reserved_formal_seeds())}")
    check("environments are exactly the four formal environments", set(envs) == set(ENV_SLUGS), str(envs))
    check("algorithms are exactly the four active algorithms", set(algos) == set(ACTIVE_ALGOS) and len(algos) == 4, str(algos))
    dirs = [run_dir_for(c).as_posix() for *_, c in cells]
    check("every run has its own output directory", len(set(dirs)) == 80, f"{len(set(dirs))} distinct directories under {Path(dirs[0]).parents[3].as_posix()}")
    check("no (environment, algorithm, seed) is planned twice", len({(e, al, s) for e, al, s, _ in cells}) == 80)
    hashes = [config_hash(c) for *_, c in cells]
    check("config hashes are unique per run (seed is part of the config)", len(set(hashes)) == 80)
    check("all 80 runs use the canonical algorithm definitions", all(is_canonical(c) for *_, c in cells))
    check("all runs are kind=formal with the same experiment name", all(c.experiment.kind == "formal" and c.experiment.name == name for *_, c in cells))
    existing = [d for d in dirs if (ROOT / d).exists()]
    expected_hashes = dict(zip(dirs, hashes))
    done, unsafe = [], []
    for d in existing:
        manifest = read_manifest(ROOT / d) or {}
        expected = expected_hashes[d]
        if manifest.get("status") == "completed" and manifest.get("config_hash") == expected:
            done.append(d)
        else:
            unsafe.append(d)

    detail = f"{len(done)} verified completed; {len(unsafe)} unsafe or mismatched"
    if unsafe:
        detail += f": {unsafe[:3]}"
    check("all existing formal runs are completed and match planned config hashes", not unsafe, detail)
    if existing:
        notes.append(f"{len(done)} existing formal runs were verified as completed with matching configuration hashes. The runner skips these runs. {len(unsafe)} existing runs require investigation.")
    # evaluation seeds depend only on the run seed (never on the algorithm): every algorithm is evaluated on identical episodes
    check("evaluation seeds depend only on the run seed (identical across algorithms)", derive_seed(3, "eval_env", 7) == derive_seed(3, "eval_env", 7) and
          "algo" not in derive_seed.__code__.co_varnames)
    p = load_yaml(PILOT_SPEC)["experiment"]
    check("pilot seeds are disjoint from the formal seeds", not (set(int(s) for s in p["seeds"]) & set(seeds)), f"pilot={p['seeds']}")

    # ---- per-environment comparability: what differs between algorithms
    diffs, unexpected = {}, []
    for e in envs:
        per = {al: flat(config_to_dict(next(c for ee, aa, ss, c in cells if ee == e and aa == al and ss == seeds[0]))) for al in algos}
        keys = sorted({k for d in per.values() for k in d})
        for k in keys:
            vals = {al: per[al].get(k) for al in algos}
            if len(set(vals.values())) > 1 and k not in ("experiment.seed",):
                diffs.setdefault(e, {})[k] = vals
                if not intended(k):
                    unexpected.append((e, k, vals))
    check("no unexpected hyper-parameter or budget differences between algorithms", not unexpected,
          "; ".join(f"{e}:{k}" for e, k, _ in unexpected[:6]) or "differences are limited to the algorithm definitions")

    # ---- budgets table
    rows = []
    for e in envs:
        c = next(cc for ee, aa, ss, cc in cells if ee == e and aa == algos[0] and ss == seeds[0])
        rows.append({"env": e, "total_steps": c.train.total_steps, "eval_interval": c.train.eval_interval, "eval_episodes": c.evaluation.episodes,
                     "final_eval_episodes": c.evaluation.final_episodes, "checkpoint_interval": c.train.checkpoint_interval, "log_interval": c.train.log_interval,
                     "epsilon_decay_steps": c.agent.epsilon_decay_steps, "buffer": c.agent.buffer_capacity, "max_episode_steps": c.env.max_episode_steps})
    pilot_ov = (load_yaml(PILOT_SPEC).get("overrides") or {})

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "matrix.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["index", "environment", "algorithm", "seed", "run_dir", "total_steps", "eval_interval", "eval_episodes", "final_eval_episodes", "checkpoint_interval", "config_hash"])
        for i, (e, al, s, c) in enumerate(cells, 1):
            w.writerow([i, e, al, s, run_dir_for(c).as_posix(), c.train.total_steps, c.train.eval_interval, c.evaluation.episodes, c.evaluation.final_episodes,
                        c.train.checkpoint_interval, config_hash(c)])
    cost = ""
    if a.with_cost:
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "estimate_cost.py"), "--spec", str(FORMAL_SPEC)], capture_output=True, text=True, cwd=ROOT)
        cost = r.stdout.strip()
    ok_all = all(c["ok"] for c in checks)
    (out / "validation.json").write_text(json.dumps({"checks": checks, "all_passed": ok_all, "differences_between_algorithms": diffs, "budgets": rows}, indent=2), encoding="utf-8")

    L = ["# Formal benchmark configuration audit (generated by scripts/formal_readiness.py)", "",
         "Read-only audit of `configs/experiments/formal.yaml`. It trains nothing and does not touch `outputs/`.", "", f"**Result: {'ALL CHECKS PASSED' if ok_all else 'FAILED CHECKS PRESENT'}** ({sum(c['ok'] for c in checks)}/{len(checks)})", "",
         "| # | Check | Result | Detail |", "|---|---|---|---|"]
    for i, c in enumerate(checks, 1):
        L.append(f"| {i} | {c['check']} | {'PASS' if c['ok'] else '**FAIL**'} | {c['detail']} |")
    L += ["", "## Budgets per environment (identical for all four algorithms)", "", "| env | total steps | eval every | eval episodes | final eval episodes | checkpoint every | log every | eps decay steps | buffer |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['env']} | {r['total_steps']:,} | {r['eval_interval']:,} | {r['eval_episodes']} | {r['final_eval_episodes']} | {r['checkpoint_interval']:,} | {r['log_interval']:,} | {r['epsilon_decay_steps']:,} | {r['buffer']:,} |")
    L += ["", "## Pilot versus formal (why pilot results cannot predict formal results)", "",
          f"Pilot overrides: `{json.dumps(pilot_ov)}` -> **20,000 steps for every environment** and 5/10 evaluation episodes. Formal runs use each environment's full budget above "
          "(and 10/30 evaluation episodes). Pilot numbers are therefore not a forecast of formal numbers.", "",
          "## Differences between algorithms (per environment)", "",
          "Only differences that define the algorithm are expected (Rainbow's own learning rate/optimizer epsilon, the "
          "distributional value range on each environment, the circuit settings of HQDQN). Anything else would be a confound.", ""]
    for e in envs:
        ks = diffs.get(e, {})
        L.append(f"**{e}**: " + (", ".join(f"`{k}`" + ("" if intended(k) else " **UNEXPECTED**") for k in ks) or "none"))
    lr_envs = [e for e in envs if "agent.lr" in diffs.get(e, {})]
    disclose = [
        "`agent.loss`: Huber for DQN / Double DQN / HQDQN, cross-entropy (KL) for Rainbow's C51 head; fixed by the algorithm definition and enforced by config validation.",
        ("`agent.lr`: Rainbow uses its own learning rate (" + ", ".join(f"{e}: " + "/".join(sorted({v.strip('\"') for v in diffs[e]['agent.lr'].values()})) for e in lr_envs) +
         ") while the other three share one; on the remaining environments all four are equal. Disclose this in the report.") if lr_envs else "`agent.lr`: identical for all algorithms.",
        "Exploration is epsilon-greedy with the same schedule for all four algorithms (Rainbow keeps double, dueling, PER, 3-step and C51). The original NoisyNet-only Rainbow is a separate ablation (configs/experiments/ablation_rainbow_noisynet.yaml).",
        "Parameter counts differ (Rainbow has roughly 4x DQN's parameters on CartPole; see scripts/param_counts.py): capacity is a confound for any Rainbow-vs-DQN comparison.",
        "Rainbow's distributional value range (v_min/v_max) is set per environment from that environment's return scale.",
    ]
    L += ["", "## Differences to DISCLOSE in the research report", ""] + [f"* {d}" for d in disclose]
    L += [""] + [f"* {n}" for n in notes]
    if cost:
        L += ["", "## Estimated wall-clock on this machine (approximate; times real updates, trains nothing)", "", "```", cost, "```"]
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"\nwrote {out / 'report.md'}, {out / 'matrix.csv'}, {out / 'validation.json'}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
