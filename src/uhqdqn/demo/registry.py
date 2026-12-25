"""Model registry for the demo. Every model carries a provenance BADGE; nothing is presented without one.

PRETRAINED        checkpoint in demo_models/ produced by scripts/make_demo_models.py (manifest records seed, budget, evaluation)
SAVED EXPERIMENT  completed + verified run found under outputs/ (pilot / formal / dev)
LIVE TRAINING     run started from the dashboard (demo_runs/); snapshot of the current policy while training
UNTRAINED         randomly initialised network (architecture view / baseline contrast); never shown as a result
(NEW EVALUATION labels numbers produced by evaluating a model inside this session; it is not a model source.)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..agents import build_agent
from ..checkpoint import CheckpointError, load_checkpoint
from ..variants import ACTIVE_ALGOS, VARIANTS, available_algos, planned_error
from ..config import ConfigError, all_env_slugs, build_config, config_from_dict, env_slug_of, validate
from ..envs import env_dims, make_env
from ..io_utils import MANIFEST_NAME, read_manifest, read_text_shared, sha256_file, verify_manifest
from . import paths

BADGES = ("PRETRAINED", "SAVED EXPERIMENT", "NEW EVALUATION", "LIVE TRAINING", "UNTRAINED")
_verify_cache: Dict[Tuple[str, float], Tuple[bool, List[str]]] = {}
_sha_cache: Dict[Tuple[str, float, int], str] = {}


class DemoError(RuntimeError):
    """User-facing error (shown in the dashboard)."""


def _sha(path: Path) -> str:
    st = path.stat()
    key = (str(path), st.st_mtime, st.st_size)
    if key not in _sha_cache:
        _sha_cache[key] = sha256_file(path)
    return _sha_cache[key]


def _verified(run_dir: Path) -> Tuple[bool, List[str]]:
    m = run_dir / MANIFEST_NAME
    key = (str(run_dir), m.stat().st_mtime)
    if key not in _verify_cache:
        _verify_cache[key] = verify_manifest(run_dir)
    return _verify_cache[key]


def _eval_block(d: Optional[Dict[str, Any]], episodes: Optional[int], source: str) -> Optional[Dict[str, Any]]:
    if not d:
        return None
    return {"episodes": episodes, "mean_return": d.get("mean_return"), "std_return": d.get("std_return"),
            "success_rate": d.get("success_rate"), "mean_length": d.get("mean_length"), "source": source}


# ----------------------------------------------------------------------------------- listing
def _pretrained(root: Path) -> List[Dict[str, Any]]:
    mpath = root / "demo_models" / "manifest.json"
    if not mpath.exists():
        return []
    try:
        data = json.loads(mpath.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    out = []
    for m in data.get("models", []):
        ck = root / "demo_models" / m["checkpoint"]
        status, note = "ok", ""
        if not ck.exists():
            status, note = "missing_file", "checkpoint file not found"
        elif _sha(ck) != m.get("checkpoint_sha256"):
            status, note = "checksum_mismatch", "checkpoint differs from the manifest (modified or corrupted)"
        ev = m.get("eval") or {}
        prov = root / "demo_models" / "provenance" / m["id"]
        out.append({
            "id": f"pre:{m['id']}", "badge": "PRETRAINED", "algo": m["algo"], "label": m["algo"], "env": m["env"], "seed": m["seed"],
            "steps": m["total_steps"], "train_seconds": m.get("train_seconds"), "n_parameters": m.get("n_parameters"),
            "n_quantum_parameters": m.get("n_quantum_parameters"),
            "eval": _eval_block(ev, ev.get("episodes"), f"{ev.get('episodes')} episodes, seed stream '{ev.get('seed_stream')}', evaluated on the exported checkpoint") if ev else None,
            "status": status, "note": note or m.get("selection", ""), "trained_at": m.get("trained_at"), "attempts": m.get("attempts", 1),
            "notes": m.get("notes", ""), "curve": m.get("curve"), "_path": ck, "_kind": "pretrained", "_prov": prov,
            "_eval_full": ev, "_manifest": read_manifest(prov) or {}, "_registered": m,
        })
    return out


def _run_entry(run_dir: Path, root: Path, badge: str, prefix: str) -> Optional[Dict[str, Any]]:
    m = read_manifest(run_dir)
    if not m:
        return None
    ck = run_dir / "checkpoints" / ("latest_model.pt" if badge == "LIVE TRAINING" and (run_dir / "checkpoints" / "latest_model.pt").exists() else "last.pt")
    if not ck.exists():
        return None
    status, note, fe = m.get("status", "?"), "", None
    if (run_dir / "final_eval.json").exists():
        try:
            fe = json.loads(read_text_shared(run_dir / "final_eval.json"))
        except (OSError, json.JSONDecodeError):
            fe = None
    if badge == "SAVED EXPERIMENT":
        if status != "completed":
            return None
        ok, problems = _verified(run_dir)
        if not ok:
            status, note = "unverified", "; ".join(problems)
    rel = run_dir.relative_to(root).as_posix() if run_dir.is_relative_to(root) else run_dir.as_posix()
    last = (fe or {}).get("last")
    return {
        "id": f"{prefix}:{rel}", "badge": badge, "algo": m["algo"], "label": m.get("arm") or m["algo"], "env": m["env_slug"], "seed": m["seed"],
        "steps": m.get("env_steps"), "train_seconds": (m.get("runtime_seconds") or {}).get("train"), "n_parameters": m.get("n_parameters"),
        "n_quantum_parameters": m.get("n_quantum_parameters"),
        "eval": _eval_block(last, len(last.get("returns", [])) if last else None, "final evaluation of the last checkpoint (from final_eval.json)") if last else None,
        "status": status, "note": note, "trained_at": m.get("finished_at") or m.get("updated_at"), "notes": f"{m.get('kind')}/{m.get('experiment_name')}",
        "_path": ck, "_kind": "run", "_run_dir": run_dir, "_manifest": m, "_final": last,
    }


def list_models(root: Path = paths.PROJECT_ROOT, include_experiments: bool = True) -> List[Dict[str, Any]]:
    root = Path(root)
    out = _pretrained(root)
    live_root, out_root = root / "demo_runs", root / "outputs"
    if include_experiments and out_root.exists():
        for mp in sorted(out_root.rglob(MANIFEST_NAME)):
            e = _run_entry(mp.parent, root, "SAVED EXPERIMENT", "exp")
            if e:
                out.append(e)
    if live_root.exists():
        for mp in sorted(live_root.rglob(MANIFEST_NAME)):
            e = _run_entry(mp.parent, root, "LIVE TRAINING", "live")
            if e:
                out.append(e)
    return out


def public(entry: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in entry.items() if not k.startswith("_")}


# ----------------------------------------------------------------------------------- loading
class LoadedModel:
    def __init__(self, model_id: str, badge: str, cfg, agent, env_slug: str, meta: Dict[str, Any]):
        self.id, self.badge, self.cfg, self.agent, self.env_slug, self.meta = model_id, badge, cfg, agent, env_slug, meta

    @property
    def label(self) -> str:
        return self.meta.get("label") or self.cfg.agent.algo


def load_checkpoint_agent(path: Path, expect_env: Optional[str] = None, expect_algo: Optional[str] = None):
    """Load a checkpoint (full or model-only) into a FRESH agent. Raises DemoError with an explanation on any problem."""
    path = Path(path)
    if not path.exists():
        raise DemoError(f"Checkpoint file not found: {path}")
    try:
        payload = load_checkpoint(path)
    except CheckpointError as e:
        raise DemoError(str(e)) from None
    except Exception as e:  # corrupt pickle / truncated file
        raise DemoError(f"Checkpoint {path.name} could not be read ({type(e).__name__}); the file looks corrupted.") from None
    try:
        cfg = validate(config_from_dict(payload["config"]))
    except (ConfigError, KeyError) as e:
        raise DemoError(f"Checkpoint {path.name} has an invalid configuration: {e}") from None
    slug = env_slug_of(cfg.env.name)
    if expect_env and slug != expect_env:
        raise DemoError(f"Checkpoint was trained on '{cfg.env.name}', not on the selected environment.")
    if expect_algo and cfg.agent.algo != expect_algo:
        raise DemoError(f"Checkpoint is a '{cfg.agent.algo}' model, not '{expect_algo}'.")
    env = make_env(cfg.env)
    od, na = env_dims(env)
    env.close()
    agent = build_agent(cfg, od, na)
    state = {"online": payload["agent"]["online"]} if payload["kind"] == "full" else payload["model"]
    try:
        agent.load_model_state_dict(state)
    except RuntimeError as e:
        raise DemoError(f"Checkpoint weights do not match the network defined by its configuration: {str(e)[:200]}") from None
    return cfg, agent, slug, payload


def make_untrained(algo: str, env_slug: str, overrides: Optional[List[str]] = None, seed: int = 0):
    if algo not in VARIANTS:
        raise DemoError(f"Unknown algorithm '{algo}'. Active algorithms: {list(ACTIVE_ALGOS)}")
    if algo not in available_algos():
        raise DemoError(planned_error(algo))
    if env_slug not in all_env_slugs():
        raise DemoError(f"Unknown environment '{env_slug}'")
    try:
        cfg = build_config(algo, env_slug, seed=seed, kind="dev", set_overrides=overrides or [])
    except ConfigError as e:
        raise DemoError(f"Invalid configuration: {e}") from None
    env = make_env(cfg.env)
    od, na = env_dims(env)
    env.close()
    return cfg, build_agent(cfg, od, na)


def load_model(model_id: str, root: Path = paths.PROJECT_ROOT, expect_env: Optional[str] = None) -> LoadedModel:
    """``model_id``: 'pre:<id>', 'exp:<relative run dir>', 'live:<relative run dir>', 'untrained:<algo>:<env>'."""
    kind, _, rest = model_id.partition(":")
    if kind == "untrained":
        algo, _, env = rest.partition(":")
        cfg, agent = make_untrained(algo, env)
        return LoadedModel(model_id, "UNTRAINED", cfg, agent, env, {"label": algo, "note": "random initial weights (never trained)"})
    entries = {e["id"]: e for e in list_models(root)}
    if model_id not in entries:
        raise DemoError(f"Model '{model_id}' is not in the registry (was it deleted or is the id mistyped?)")
    e = entries[model_id]
    if e["status"] in ("missing_file", "checksum_mismatch"):
        raise DemoError(f"Model '{model_id}' cannot be loaded: {e['note']}")
    cfg, agent, slug, _ = load_checkpoint_agent(e["_path"], expect_env=expect_env)
    return LoadedModel(model_id, e["badge"], cfg, agent, slug, public(e))
