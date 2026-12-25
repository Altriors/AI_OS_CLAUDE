"""Read-only experiment monitor: an OBSERVER of ``outputs/`` that never writes to a run directory.

It discovers runs started with the normal CLI (``scripts/run_experiments.py`` / ``scripts/train.py``) by reading the files the trainer already
writes (``run_manifest.json``, ``progress.json``, ``train_log.csv``, ``eval.csv``, ``episodes.csv``, ``final_eval.json``, the PID lock and the
checkpoint files). Nothing here changes training behaviour; closing the dashboard cannot affect a run.

Rules that keep the numbers honest
* A missing value is ``None`` (JSON null), never 0. Malformed / half-written CSV rows are skipped, not zero-filled.
* Training-episode returns (``episodes.csv``) and evaluation returns (``eval.csv`` periodic, ``final_eval.json`` final) are separate fields.
* ``final_eval.json`` "last" is the primary final result; "best" (checkpoint-selected, optimistically biased) is only ever labelled as such.
* Status is derived, not trusted: a manifest that says "running" is only reported as running if the lock's process is alive
  (or, for a lock from another machine, if ``progress.json`` is fresh). Otherwise it is "interrupted" (a hard-killed process).
* A planned run with no directory yet is "queued".
"""
from __future__ import annotations

import csv
import json
import math
import os
import socket
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from ..config import ConfigError, build_config, load_yaml, run_dir_for
from ..io_utils import LOCK_NAME, MANIFEST_NAME, is_sharing_violation, open_shared, read_manifest, verify_manifest

STATUSES = ("queued", "running", "completed", "failed", "interrupted", "unknown")
RUN_DEPTH_GLOB = "*/*/*/*/seed_*"  # <kind>/<experiment>/<env>/<arm|algo>/seed_N under an outputs root
FRESH_PROGRESS_S = 900  # a lock from another host counts as running only if progress.json changed within this window
MAX_POINTS = 700


# ----------------------------------------------------------------------------------------------- low-level helpers
def pid_alive(pid: int) -> Optional[bool]:
    """True/False if the process exists; None if it cannot be determined. Never signals the process (os.kill(pid, 0) would TERMINATE it on Windows)."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return None
    if pid <= 0:
        return False
    if os.name == "nt":  # pragma: no cover - exercised only on Windows
        try:
            import ctypes
            k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
            if not h:
                return True if ctypes.get_last_error() == 5 or k32.GetLastError() == 5 else False  # 5 = access denied -> exists
            try:
                code = ctypes.c_ulong()
                if not k32.GetExitCodeProcess(h, ctypes.byref(code)):
                    return None
                return code.value == 259  # STILL_ACTIVE
            finally:
                k32.CloseHandle(h)
        except Exception:
            return None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return None
    # a zombie (exited, not yet reaped) still "exists": treat as dead via /proc when available
    try:
        with open(f"/proc/{pid}/stat", "r", encoding="utf-8") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return True


def _f(x: Any) -> Optional[float]:
    """Parse a number; '', None, NaN, inf and garbage become None (never 0)."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _i(x: Any) -> Optional[int]:
    v = _f(x)
    return None if v is None else int(v)


_READ_ATTEMPTS = 5


def _shared_read(path: Path, reader, default):
    """Run ``reader(file)`` on a file the trainer may be replacing at this very moment. The file is opened in shared mode (never blocks the trainer's os.replace);
    a missing file or a malformed one yields ``default`` ('no data'), and a transient sharing violation is retried briefly before giving up."""
    for attempt in range(_READ_ATTEMPTS):
        try:
            with open_shared(path, "r", encoding="utf-8", errors="replace", newline="") as f:
                return reader(f)
        except FileNotFoundError:
            return default
        except OSError as e:
            if is_sharing_violation(e) and attempt < _READ_ATTEMPTS - 1:
                time.sleep(0.01 * (attempt + 1))
                continue
            return default
        except (ValueError, csv.Error):
            return default
    return default


def read_json(path: Path) -> Optional[Dict[str, Any]]:
    d = _shared_read(Path(path), json.load, None)
    return d if isinstance(d, dict) else None


def read_yaml(path: Path) -> Dict[str, Any]:
    try:
        d = _shared_read(Path(path), yaml.safe_load, {})
    except yaml.YAMLError:
        return {}
    return d if isinstance(d, dict) else {}


def _stat_sig(path: Path) -> Tuple[int, int]:
    try:
        s = path.stat()
        return (s.st_mtime_ns, s.st_size)
    except OSError:
        return (0, 0)


_CSV_CACHE: Dict[str, Tuple[Tuple[int, int], List[Dict[str, str]]]] = {}


def read_csv_safe(path: Path) -> List[Dict[str, str]]:
    """Tolerant CSV reader: missing file -> []; a half-written last line or malformed row is skipped. Cached by (mtime, size)."""
    sig = _stat_sig(path)
    if sig == (0, 0):
        return []
    hit = _CSV_CACHE.get(str(path))
    if hit and hit[0] == sig:
        return hit[1]
    def _read(f):
        out: List[Dict[str, str]] = []
        rd = csv.reader(f)
        header = next(rd, None)
        if header:
            for row in rd:
                if len(row) == len(header):
                    out.append(dict(zip(header, row)))
        return out

    rows = _shared_read(path, _read, None)
    if rows is None:  # unreadable right now (not cached, so the next call tries again)
        return []
    if len(_CSV_CACHE) > 600:
        _CSV_CACHE.clear()
    _CSV_CACHE[str(path)] = (sig, rows)
    return rows


def downsample(points: List[Dict[str, Any]], limit: int = MAX_POINTS) -> List[Dict[str, Any]]:
    """Evenly thin a series to <= limit points, always keeping the first and the last."""
    n = len(points)
    if n <= limit:
        return points
    idx = sorted({round(i * (n - 1) / (limit - 1)) for i in range(limit)})
    return [points[i] for i in idx]


# ----------------------------------------------------------------------------------------------- status derivation
def derive_status(manifest: Optional[Dict[str, Any]], run_dir: Path, now: Optional[float] = None) -> Tuple[str, str]:
    """(status, human-readable reason). See module docstring: the manifest alone is not trusted for 'running'."""
    now = time.time() if now is None else now
    if manifest is None:
        lock0 = read_json(run_dir / LOCK_NAME)
        if lock0 is not None and lock0.get("host") == socket.gethostname() and pid_alive(lock0.get("pid")) is True:
            return "running", "starting up (manifest not written yet)"
        return "unknown", "run_manifest.json is missing or unreadable (malformed directory, or a run that never started)"
    raw = manifest.get("status")
    if raw == "completed":
        return "completed", ""
    if raw == "failed":
        return "failed", str(manifest.get("error") or "failed (see run_manifest.json)")
    if raw == "interrupted":
        return "interrupted", "stopped; resumable with --resume"
    if raw != "running":
        return "unknown", f"unrecognised manifest status {raw!r}"
    lock = read_json(run_dir / LOCK_NAME)
    prog_age = None
    try:
        prog_age = now - (run_dir / "progress.json").stat().st_mtime
    except OSError:
        pass
    if lock is None:
        if (run_dir / LOCK_NAME).exists():  # lock present but unreadable (being written): treat as starting
            return "running", ""
        if prog_age is not None and prog_age < 120:
            return "running", "no lock file but progress.json is fresh"
        return "interrupted", "manifest says running but there is no lock and no recent progress (process ended abnormally); resume with --resume"
    same_host = lock.get("host") == socket.gethostname()
    alive = pid_alive(lock.get("pid")) if same_host else None
    if alive is True:
        return "running", ""
    if alive is False:
        return "interrupted", (f"process {lock.get('pid')} is gone (crash, kill or power loss); resume with --resume --break-lock")
    if prog_age is not None and prog_age < FRESH_PROGRESS_S:
        return "running", "lock from another host; progress.json is recent"
    return "interrupted", "cannot confirm the process is alive and progress.json is stale; resume with --resume --break-lock if nothing else is using it"


# ----------------------------------------------------------------------------------------------- the monitor
class RunMonitor:
    def __init__(self, project_root: Path, extra_roots: Optional[List[Path]] = None):
        self.project_root = Path(project_root)
        roots = [self.project_root / "outputs"]
        env = os.environ.get("UHQDQN_MONITOR_OUTPUTS", "")
        for p in [*(extra_roots or []), *[Path(x) for x in env.split(os.pathsep) if x.strip()]]:
            p = p if p.is_absolute() else self.project_root / p
            if p not in roots:
                roots.append(p)
        self.roots = roots
        cfg = self.project_root / "configs"
        # a data root without its own configs/ (e.g. UHQDQN_ROOT pointing elsewhere) falls back to the installed project's specs
        self.config_dir = cfg if (cfg / "experiments").is_dir() else Path(__file__).resolve().parents[3] / "configs"

    # -- discovery -----------------------------------------------------------------------------------------------
    def _rid(self, root: Path, run_dir: Path) -> str:
        return f"{root.name}/{run_dir.relative_to(root).as_posix()}"

    def run_dirs(self) -> List[Tuple[Path, Path]]:
        out = []
        for root in self.roots:
            if root.is_dir():
                out += [(root, d) for d in sorted(root.glob(RUN_DEPTH_GLOB)) if d.is_dir()]
        return out

    def locate(self, rid: str) -> Tuple[Path, Path]:
        for root, d in self.run_dirs():
            if self._rid(root, d) == rid:
                return root, d
        raise KeyError(f"unknown run '{rid}'")

    # -- one run -------------------------------------------------------------------------------------------------
    def summary(self, root: Path, d: Path, now: Optional[float] = None) -> Dict[str, Any]:
        manifest = read_manifest(d)
        status, note = derive_status(manifest, d, now)
        m = manifest or {}
        prog = read_json(d / "progress.json") or {}
        rel = d.relative_to(root).parts  # kind, experiment, env, arm, seed_N
        # Runs moved under outputs/historical/ still say kind="formal"/experiment_name="formal_v1" INSIDE their manifest (never edited). The LOCATION decides.
        archived = len(rel) > 0 and rel[0] == "historical"
        step = _i(prog.get("global_step"))
        if step is None:
            step = _i(m.get("env_steps"))
        total = _i(prog.get("total_steps")) or _i(m.get("total_steps_budget"))
        if status == "completed" and total:
            step = total if step is None else step
        evals = read_csv_safe(d / "eval.csv")
        last_eval = evals[-1] if evals else None
        runtime = (m.get("runtime_seconds") or {}).get("total")
        cks = {n: (d / "checkpoints" / n) for n in ("last.pt", "best.pt", "latest_model.pt")}
        age = None
        try:
            age = round((now or time.time()) - (d / "progress.json").stat().st_mtime, 1)
        except OSError:
            pass
        return {
            "id": self._rid(root, d), "root": root.name, "archived": archived, "kind": "historical" if archived else (m.get("kind") or (rel[0] if len(rel) > 0 else None)),
            "experiment": rel[1] if archived and len(rel) > 1 else (m.get("experiment_name") or (rel[1] if len(rel) > 1 else None)), "env": m.get("env_slug") or (rel[2] if len(rel) > 2 else None),
            "envName": m.get("env"), "algo": m.get("algo"), "arm": m.get("arm"), "seed": m.get("seed") if m.get("seed") is not None else _i(rel[4].split("_")[-1]) if len(rel) > 4 else None,
            "status": status, "statusNote": note, "manifestStatus": m.get("status"), "error": m.get("error") if status == "failed" else None,
            "step": step, "totalSteps": total, "pct": (round(100.0 * min(step, total) / total, 1) if step is not None and total else None),
            "episodes": _i(prog.get("episodes")) if prog.get("episodes") is not None else _i(m.get("episodes")),
            "elapsedS": _f(prog.get("elapsed_s")) if status != "completed" else _f(runtime), "runtimeS": _f(runtime),
            "epsilon": _f(prog.get("epsilon")), "loss": _f(prog.get("loss")), "lastTrainReturn": _f(prog.get("last_return")),
            "lastEvalMean": _f(last_eval.get("mean_return")) if last_eval else None, "lastEvalSuccess": _f(last_eval.get("success_rate")) if last_eval else None,
            "lastEvalStep": _i(last_eval.get("global_step")) if last_eval else None, "bestEvalReturn": _f(prog.get("best_eval_return")),
            "updatedAt": m.get("updated_at"), "progressAgeS": age, "resumable": status in ("interrupted", "failed") and cks["last.pt"].exists(),
            "checkpoints": {n: p.exists() for n, p in cks.items()}, "configHash": m.get("config_hash"), "canonical": m.get("canonical_algorithm"),
        }

    def detail(self, rid: str) -> Dict[str, Any]:
        root, d = self.locate(rid)
        s = self.summary(root, d)
        manifest = read_manifest(d) or {}
        cfg: Dict[str, Any] = read_yaml(d / "config.yaml")
        ev = [{"step": _i(r.get("global_step")), "mean": _f(r.get("mean_return")), "std": _f(r.get("std_return")), "success": _f(r.get("success_rate")),
               "length": _f(r.get("mean_length")), "episodes": _i(r.get("n_episodes"))} for r in read_csv_safe(d / "eval.csv")]
        tr = [{"step": _i(r.get("global_step")), "loss": _f(r.get("loss")), "epsilon": _f(r.get("epsilon")), "meanQ": _f(r.get("mean_q")),
               "gradNorm": _f(r.get("grad_norm")), "stepsPerS": _f(r.get("steps_per_s")), "beta": _f(r.get("beta"))} for r in read_csv_safe(d / "train_log.csv")]
        eps_rows = read_csv_safe(d / "episodes.csv")
        eps = [{"episode": _i(r.get("episode")), "step": _i(r.get("global_step")), "return": _f(r.get("return")), "length": _i(r.get("length")),
                "success": _f(r.get("success")), "epsilon": _f(r.get("epsilon"))} for r in eps_rows]
        fe = read_json(d / "final_eval.json") or {}

        def final(block: str) -> Optional[Dict[str, Any]]:
            b = fe.get(block)
            if not isinstance(b, dict):
                return None
            return {"meanReturn": _f(b.get("mean_return")), "stdReturn": _f(b.get("std_return")), "successRate": _f(b.get("success_rate")),
                    "episodes": len(b.get("returns") or []), "meanLength": _f(b.get("mean_length"))}

        cks = []
        for name in ("last.pt", "best.pt", "latest_model.pt"):
            p = d / "checkpoints" / name
            if p.exists():
                st = p.stat()
                cks.append({"name": name, "sizeBytes": st.st_size, "modified": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(st.st_mtime)),
                            "role": {"last.pt": "full resume checkpoint", "best.pt": "model-only, selected on evaluation (biased)", "latest_model.pt": "model-only snapshot of the current policy"}[name]})
        integrity = None
        if s["status"] == "completed":
            ok, problems = verify_manifest(d)
            integrity = {"verified": ok, "problems": problems}
        agent = cfg.get("agent") or {}
        return {
            "source": "live" if s["status"] == "running" else "recorded", "run": s,
            "config": {"algo": agent.get("algo"), "network": agent.get("network"), "learningRate": _f(agent.get("lr", agent.get("learning_rate"))),
                       "learningRateNote": "configured constant (no scheduler is logged)", "gamma": _f(agent.get("gamma")), "batchSize": agent.get("batch_size"),
                       "totalSteps": (cfg.get("train") or {}).get("total_steps"), "evalInterval": (cfg.get("train") or {}).get("eval_interval"),
                       "evalEpisodes": (cfg.get("evaluation") or {}).get("episodes"), "checkpointInterval": (cfg.get("train") or {}).get("checkpoint_interval")},
            "manifest": {"configHash": manifest.get("config_hash"), "canonical": manifest.get("canonical_algorithm"), "nParameters": manifest.get("n_parameters"),
                         "gradientUpdates": manifest.get("gradient_updates"), "runtimeSeconds": manifest.get("runtime_seconds"), "resumeSteps": manifest.get("resume_steps"),
                         "createdAt": manifest.get("created_at"), "finishedAt": manifest.get("finished_at")},
            "series": {"eval": ev, "train": downsample(tr), "episodes": downsample(eps),
                       "labels": {"eval": "periodic evaluation (fixed seeds, epsilon per config)", "episodes": "TRAINING episodes (exploratory policy)",
                                  "train": "learner statistics (mean over each logging window)"}},
            "finalEval": {"last": final("last"), "best": final("best"), "primary": fe.get("primary_checkpoint"),
                          "note": "'last' is the primary result; 'best' is selected on the evaluation curve and is optimistically biased"} if fe else None,
            "checkpoints": cks, "integrity": integrity,
        }

    # -- lists / signatures --------------------------------------------------------------------------------------
    def runs(self, kind: Optional[str] = None, name: Optional[str] = None, status: Optional[str] = None) -> List[Dict[str, Any]]:
        now = time.time()
        out = [self.summary(r, d, now) for r, d in self.run_dirs()]
        return [x for x in out if (not kind or x["kind"] == kind) and (not name or x["experiment"] == name) and (not status or x["status"] == status)]

    def signature(self, rid: Optional[str] = None) -> str:
        """Cheap change detector for the SSE stream: derived statuses + mtimes of the files that change while training."""
        parts: List[Any] = []
        for root, d in self.run_dirs():
            m = _stat_sig(d / MANIFEST_NAME)
            p = _stat_sig(d / "progress.json")
            parts.append((self._rid(root, d), m, p, (d / LOCK_NAME).exists(), derive_status(read_manifest(d), d)[0]))
            if rid and self._rid(root, d) == rid:
                parts.append([_stat_sig(d / n) for n in ("eval.csv", "train_log.csv", "episodes.csv", "final_eval.json")])
        return json.dumps(parts, default=str)

    # -- experiment specs / the planned matrix -------------------------------------------------------------------
    def plans(self) -> List[Dict[str, Any]]:
        out = []
        for f in sorted((self.config_dir / "experiments").glob("*.yaml")):
            try:
                spec = load_yaml(f)
                ex = spec.get("experiment", {})
                if ex.get("kind") in ("pilot", "formal") and ex.get("name"):
                    out.append({"id": f.stem, "file": f"configs/experiments/{f.name}", "kind": ex["kind"], "name": ex["name"],
                                "nRuns": len(self._expand(spec)), "seeds": [int(s) for s in ex.get("seeds", [])],
                                "environments": ex.get("environments"), "algorithms": ex.get("algorithms")})
            except (ConfigError, OSError, yaml.YAMLError, KeyError, TypeError):
                continue
        return out

    @staticmethod
    def _expand(spec: Dict[str, Any]) -> List[Tuple[str, int, Dict[str, Any]]]:
        """Same expansion as scripts/run_experiments.plan_runs (without CLI filters/tiers): (env, seed, arm)."""
        from ..config import ACTIVE_ALGOS, ENV_SLUGS
        ex = spec.get("experiment", {})
        envs = ex.get("environments", list(ENV_SLUGS))
        seeds = [int(s) for s in ex.get("seeds", [])]
        if spec.get("arms"):
            return [(e, s, {"name": a["name"], "algo": a["algo"], "set": list(a.get("set", [])) + list((a.get("per_env") or {}).get(e, []))})
                    for e in envs for s in seeds for a in spec["arms"]]
        algos = ex.get("algorithms", list(ACTIVE_ALGOS))
        return [(e, s, {"name": None, "algo": a, "set": []}) for e in envs for s in seeds for a in algos]

    def matrix(self, plan_id: str) -> Dict[str, Any]:
        spec_path = self.config_dir / "experiments" / f"{Path(plan_id).stem}.yaml"
        if not spec_path.is_file():
            raise KeyError(f"unknown experiment plan '{plan_id}'")
        spec = load_yaml(spec_path)
        ex = spec["experiment"]
        kind, name = ex["kind"], ex["name"]
        overrides = dict(spec.get("overrides") or {})
        found = {s["id"]: s for s in self.runs(kind=kind, name=name)}
        # discovered runs keyed by (env, arm|algo, seed) so a different outputs root still matches the plan
        by_key = {(s["env"], s["arm"] or s["algo"], s["seed"]): s for s in found.values()}
        cells, used = [], set()
        for pc in self._plan_cells(spec_path, spec, kind, name, overrides):
            hit = by_key.get((pc["env"], pc["label"], pc["seed"]))
            if hit:
                used.add(hit["id"])
            cells.append({**{k: v for k, v in pc.items() if k not in ("plannedHash", "_cfg")},
                          "status": hit["status"] if hit else "queued", "statusNote": hit["statusNote"] if hit else "",
                          "runId": hit["id"] if hit else None, "step": hit["step"] if hit else None, "pct": hit["pct"] if hit else 0.0,
                          "runtimeS": hit["runtimeS"] if hit else None, "elapsedS": hit["elapsedS"] if hit else None,
                          "checkpoints": hit["checkpoints"] if hit else None, "resumable": hit["resumable"] if hit else False,
                          "lastEvalMean": hit["lastEvalMean"] if hit else None, "lastEvalSuccess": hit["lastEvalSuccess"] if hit else None,
                          "configMatchesPlan": self._matches_plan(hit, pc) if hit else None})
        unexpected = [{"runId": i, "algo": s["algo"], "env": s["env"], "seed": s["seed"], "status": s["status"]} for i, s in found.items() if i not in used]
        counts = {k: sum(1 for c in cells if c["status"] == k) for k in STATUSES}
        pct = round(sum((100.0 if c["status"] == "completed" else (c["pct"] or 0.0)) for c in cells) / max(1, len(cells)), 1)

        def group(key: str) -> List[Dict[str, Any]]:
            out = []
            for v in sorted({c[key] for c in cells}, key=lambda x: (str(x))):
                cs = [c for c in cells if c[key] == v]
                out.append({"key": v, "total": len(cs), **{k: sum(1 for c in cs if c["status"] == k) for k in STATUSES},
                            "pct": round(sum((100.0 if c["status"] == "completed" else (c["pct"] or 0.0)) for c in cs) / len(cs), 1)})
            return out

        return {"source": "recorded", "plan": {"id": spec_path.stem, "kind": kind, "name": name, "file": f"configs/experiments/{spec_path.name}"},
                "total": len(cells), "counts": counts, "pct": pct, "cells": cells, "byAlgorithm": group("label"), "byEnvironment": group("env"),
                "bySeed": group("seed"), "unexpected": unexpected, "estimate": self._estimate(cells)}

    _PLAN_CACHE: Dict[str, Tuple[float, List[Dict[str, Any]]]] = {}

    def _plan_cells(self, spec_path: Path, spec: Dict[str, Any], kind: str, name: str, overrides: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Expected runs of a spec (built with the SAME build_config the runner uses). Cached until any non-planned config file changes."""
        stamp = max([f.stat().st_mtime for f in self.config_dir.rglob("*.yaml") if "planned" not in f.parts] or [0.0])
        key = f"{self.project_root}|{spec_path}"
        hit = self._PLAN_CACHE.get(key)
        if hit and hit[0] == stamp:
            return hit[1]
        out = []
        for env, seed, arm in self._expand(spec):
            ov = {**overrides, "experiment": {**overrides.get("experiment", {}), **({"arm": arm["name"]} if arm["name"] else {})}}
            cfg = build_config(arm["algo"], env, seed=seed, kind=kind, name=name, spec_overrides=ov, set_overrides=arm["set"])
            out.append({"env": env, "algo": arm["algo"], "arm": arm["name"], "label": arm["name"] or arm["algo"], "seed": seed,
                        "plannedSteps": cfg.train.total_steps, "evalInterval": cfg.train.eval_interval, "evalEpisodes": cfg.evaluation.episodes,
                        "expectedPath": run_dir_for(cfg).as_posix(), "plannedHash": self._hash(cfg), "_cfg": cfg})
        self._PLAN_CACHE[key] = (stamp, out)
        return out

    _OUT_ROOT_CACHE: Dict[str, Tuple[int, Optional[str]]] = {}

    def _recorded_output_root(self, run_id: str) -> Optional[str]:
        root, d = self.locate(run_id)
        sig = _stat_sig(d / "config.yaml")[0]
        hit = self._OUT_ROOT_CACHE.get(str(d))
        if hit and hit[0] == sig:
            return hit[1]
        val = (read_yaml(d / "config.yaml").get("experiment") or {}).get("output_root")
        self._OUT_ROOT_CACHE[str(d)] = (sig, val)
        return val

    def _matches_plan(self, hit: Dict[str, Any], pc: Dict[str, Any]) -> Optional[bool]:
        """True if the run's recorded config hash equals the planned config's hash. The hash covers experiment.output_root, so the plan is rebuilt
        with the run's OWN recorded output_root: only real differences (budgets, hyper-parameters, seed, code defaults) can make this False."""
        from dataclasses import replace
        rec = hit.get("configHash")
        if not rec:
            return None
        root = self._recorded_output_root(hit["id"])
        cfg = pc["_cfg"]
        if root is not None:
            cfg = replace(cfg, experiment=replace(cfg.experiment, output_root=root))
        return rec == self._hash(cfg)

    @staticmethod
    def _hash(cfg) -> str:
        from ..config import config_hash
        return config_hash(cfg)

    def _estimate(self, cells: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Remaining-time estimate from COMPLETED runs of the same (algorithm, environment) found under the scanned outputs roots.

        Approximate: wall-clock depends on the machine and on what else runs; HQDQN is dominated by circuit simulation."""
        done: Dict[Tuple[str, str], List[float]] = {}
        for s in self.runs(status="completed"):
            if s["runtimeS"] and not s.get("archived"):
                done.setdefault((s["algo"], s["env"]), []).append(s["runtimeS"] / max(1, s["totalSteps"] or 1))  # seconds per training step
        remaining, missing = 0.0, set()
        for c in cells:
            if c["status"] == "completed":
                continue
            rates = done.get((c["algo"], c["env"]))
            if not rates:
                missing.add(f"{c['algo']}/{c['env']}")
                continue
            frac_left = 1.0 - (c["pct"] or 0.0) / 100.0
            remaining += (sum(rates) / len(rates)) * c["plannedSteps"] * frac_left
        return {"remainingSeconds": round(remaining) if remaining or not missing else None, "complete": not missing,
                "missingReference": sorted(missing),
                "note": "approximate; extrapolated from completed runs of the same algorithm/environment on THIS machine (seconds per step x steps left). "
                        "Combinations with no completed run are not included."}

    # -- results (final evaluation) ------------------------------------------------------------------------------
    def results(self, kind: str, name: str) -> Dict[str, Any]:
        from ..analysis.aggregate import collect_runs, summarize
        recs: List[Dict[str, Any]] = []
        excluded: List[Dict[str, Any]] = []
        for root in self.roots:
            base = root / kind / name
            if base.is_dir():
                r, x = collect_runs(base, include_noncanonical=True)
                recs += r
                excluded += x
        runs = [{"env": r["env"], "algo": r["algo"], "seed": r["seed"], "finalMean": _f(r["last"].get("mean_return")), "finalStd": _f(r["last"].get("std_return")),
                 "finalSuccess": _f(r["last"].get("success_rate")), "finalEpisodes": len(r["last"].get("returns") or []),
                 "bestCheckpointMean": _f((r.get("best") or {}).get("mean_return")), "runtimeS": _f(r.get("runtime_total_s")),
                 "trainRuntimeS": _f(r.get("runtime_train_s")), "inferenceMs": _f(r.get("inference_ms")), "parameters": r.get("n_parameters"),
                 "envSteps": r.get("env_steps"), "runDir": os.path.relpath(r["run_dir"], self.project_root).replace("\\", "/")} for r in recs]
        rows = []
        for s in summarize(recs):
            # summarize() writes "" for not-applicable fields and may emit NaN: both become null (missing), never 0
            rows.append({k: (None if v == "" or (isinstance(v, float) and not math.isfinite(v)) else v) for k, v in s.items()})
        return {"source": "recorded", "kind": kind, "name": name, "runs": runs, "summary": rows,
                "excluded": [{"runDir": os.path.relpath(x["run_dir"], self.project_root).replace("\\", "/"), "reason": x["reason"]} for x in excluded],
                "labels": {"final": "final evaluation of the LAST checkpoint (primary, unselected)", "bestCheckpoint": "best periodic checkpoint (selected on evaluation, biased; NOT a final result)"},
                "note": "Only verified completed runs are included; unfinished, failed or tampered runs are listed in `excluded`, never counted as zero."}

    def curves(self, kind: str, name: str, env: Optional[str] = None) -> Dict[str, Any]:
        """Periodic-evaluation curves per run and the across-seed mean/std on steps common to every seed of that algorithm."""
        groups: Dict[Tuple[str, str], Dict[int, List[Dict[str, Any]]]] = {}
        for s in self.runs(kind=kind, name=name):
            if env and s["env"] != env:
                continue
            if s["status"] not in ("completed", "running", "interrupted"):
                continue
            root, d = self.locate(s["id"])
            pts = [{"step": _i(r.get("global_step")), "mean": _f(r.get("mean_return")), "success": _f(r.get("success_rate"))} for r in read_csv_safe(d / "eval.csv")]
            pts = [p for p in pts if p["step"] is not None and p["mean"] is not None]
            if pts:
                groups.setdefault((s["env"], s["arm"] or s["algo"]), {})[s["seed"]] = pts
        out = []
        for (e, label), per_seed in sorted(groups.items()):
            steps = sorted(set.intersection(*[{p["step"] for p in pts} for pts in per_seed.values()])) if per_seed else []
            agg = []
            for st in steps:
                vals = [next(p["mean"] for p in pts if p["step"] == st) for pts in per_seed.values()]
                sv = [next(p["success"] for p in pts if p["step"] == st) for pts in per_seed.values()]
                mean = sum(vals) / len(vals)
                std = math.sqrt(sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)) if len(vals) > 1 else None
                succ = [x for x in sv if x is not None]
                agg.append({"step": st, "mean": mean, "std": std, "n": len(vals), "success": (sum(succ) / len(succ)) if succ else None})
            out.append({"env": e, "label": label, "seeds": sorted(per_seed), "perSeed": {str(k): v for k, v in per_seed.items()}, "mean": agg})
        return {"source": "recorded", "kind": kind, "name": name, "items": out,
                "note": "periodic evaluation (training-time, fixed evaluation seeds). Across-seed mean/std only where every listed seed has that step; std is null for one seed."}
