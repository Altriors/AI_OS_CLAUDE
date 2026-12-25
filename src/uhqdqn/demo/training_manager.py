"""Starts/stops/monitors REAL training runs (scripts/train.py in a subprocess) so the dashboard stays responsive.

The dashboard never re-implements training: it launches the existing pipeline, polls its files (progress.json, episodes.csv,
train_log.csv, eval.csv, manifest) and requests a graceful stop through a STOP file.

* every Start creates its own run directory (demo_runs/dev/live_<run id>/...): nothing is ever overwritten;
* PAUSE = graceful stop to a resumable checkpoint (the process exits); RESUME = a new process continuing from that checkpoint
  (valid continuation, not bit-identical - see docs/REPRODUCIBILITY.md); STOP = the same graceful stop, reported as terminal;
* only keys listed in the config schema are accepted, each validated by type/range and then by the project's strict config system.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from ..config import ConfigError, all_env_slugs, build_config, reserved_formal_seeds, run_dir_for
from ..io_utils import atomic_write_json, read_manifest, read_text_shared
from ..metrics import read_csv_rows
from ..training import STOP_FILE
from ..variants import ACTIVE_ALGOS, VARIANTS, available_algos, planned_error
from . import paths
from .registry import DemoError

LIVE_PREFIX = "live_"
PROJECT_CODE_ROOT = Path(__file__).resolve().parents[3]  # where scripts/train.py lives (data roots may be elsewhere, e.g. in tests)


# ----------------------------------------------------------------------------------- config schema
def _field(key, label, typ, default, group, help="", **kw) -> Dict[str, Any]:
    d = {"key": key, "label": label, "type": typ, "default": default, "group": group, "help": help}
    d.update({k: v for k, v in kw.items() if v is not None})
    return d


def config_fields(algo: str, env_slug: str) -> List[Dict[str, Any]]:
    """Fields the user may set for this algorithm on this environment. Defaults come from the real resolved configuration."""
    if algo not in VARIANTS:
        raise DemoError(f"Unknown algorithm '{algo}'. Active algorithms: {list(ACTIVE_ALGOS)}")
    if algo not in available_algos():
        raise DemoError(planned_error(algo))
    if env_slug not in all_env_slugs():
        raise DemoError(f"Unknown environment '{env_slug}'")
    cfg = build_config(algo, env_slug)
    a, q, spec = cfg.agent, cfg.quantum, VARIANTS[algo]
    F = [
        _field("train.total_steps", "Training steps", "integer", 5000, "Run", "Environment steps (live demo range 500 - 1,000,000)", min=500, max=1_000_000, step=500),
        _field("experiment.seed", "Seed", "integer", 3000, "Run", "Seeds 0-4 are reserved for the formal benchmark", min=0, max=2_147_483_647),
        _field("agent.lr", "Learning rate", "number", a.lr, "Learning", "Optimizer step size", min=1e-6, max=0.1),
        _field("agent.gamma", "Discount factor", "number", a.gamma, "Learning", min=0.8, max=0.9999, step=0.001),
        _field("agent.batch_size", "Batch size", "integer", a.batch_size, "Learning", min=16, max=512, step=16),
        _field("agent.learning_starts", "Learning starts (transitions)", "integer", min(a.learning_starts, 500), "Learning",
               "Uniform-random warm-up before learning; the project's per-environment default is " + str(a.learning_starts), min=16, max=20000, step=16),
        _field("agent.target_update.interval", "Target sync interval (gradient updates)", "integer", a.target_update.interval, "Learning", min=1, max=5000),
    ]
    if not a.noisy:
        F += [_field("agent.epsilon_decay_steps", "Epsilon decay steps", "integer", min(a.epsilon_decay_steps, 3000), "Exploration",
                     "Linear decay from 1.0; the project default for this environment is " + str(a.epsilon_decay_steps), min=1, max=500000),
              _field("agent.epsilon_end", "Final epsilon", "number", a.epsilon_end, "Exploration", min=0.0, max=1.0, step=0.01)]
    if spec.n_step > 1 or spec.family == "rainbow":
        F.append(_field("agent.n_step", "n-step window", "integer", a.n_step, "Replay / returns", "Multi-step return length (never crosses episode ends)", min=2, max=10))
    if a.prioritized:
        F += [_field("agent.per.alpha", "PER alpha", "number", a.per.alpha, "Replay / returns", "Priority exponent", min=0.0, max=1.0, step=0.05),
              _field("agent.per.beta_start", "PER beta (start)", "number", a.per.beta_start, "Replay / returns", "Importance-sampling exponent, annealed to 1", min=0.0, max=1.0, step=0.05)]
    if spec.family == "rainbow":
        F += [_field("agent.rainbow.num_atoms", "C51 atoms", "integer", a.rainbow.num_atoms, "Rainbow", "Support size of the categorical return distribution", min=11, max=201),
              _field("agent.rainbow.noisy_std", "Noisy-net sigma", "number", a.rainbow.noisy_std, "Rainbow", min=0.05, max=1.0, step=0.05)]
    if spec.family in ("hybrid", "bottleneck"):
        grp = "Quantum circuit" if spec.family == "hybrid" else "Bottleneck"
        F.append(_field("quantum.n_qubits", "Qubits" if spec.family == "hybrid" else "Bottleneck width", "integer", q.n_qubits, grp,
                        "4-8 (classical simulation cost grows exponentially)" if spec.family == "hybrid" else "Same width as the circuit it replaces", min=4, max=8))
        F.append(_field("quantum.measurement", "Measurement", "select", q.measurement, grp, "z: <Z> per qubit (n features); xyz: <X>,<Y>,<Z> per qubit (3n features)", options=["z", "xyz"]))
    if spec.family == "hybrid":
        F += [_field("quantum.n_layers", "Variational layers", "integer", q.n_layers, "Quantum circuit", min=1, max=6),
              _field("quantum.ansatz", "Ansatz", "select", q.ansatz, "Quantum circuit", options=["strongly_entangling", "basic_entangler", "hardware_efficient"]),
              _field("quantum.embedding_rotation", "Encoding rotation axis", "select", q.embedding_rotation, "Quantum circuit", options=["X", "Y", "Z"]),
              _field("quantum.reupload", "Data re-uploading", "boolean", q.reupload, "Quantum circuit", "Re-encode the input before every variational layer")]
        if a.dueling:
            F.append(_field("quantum.dueling_placement", "Dueling placement", "select", q.dueling_placement, "Quantum circuit",
                            "post_quantum: one shared circuit; separate_circuits: one circuit per stream", options=["post_quantum", "separate_circuits"]))
    return F


def validate_config_values(fields: List[Dict[str, Any]], values: Dict[str, Any]) -> Dict[str, Any]:
    """Reject unknown keys; coerce/validate each value by type and range. Returns the cleaned mapping."""
    by_key = {f["key"]: f for f in fields}
    unknown = sorted(set(values) - set(by_key))
    if unknown:
        raise DemoError(f"Unsupported setting(s) for this algorithm: {unknown}. Supported: {sorted(by_key)}")
    out: Dict[str, Any] = {}
    for k, v in values.items():
        f = by_key[k]
        t = f["type"]
        try:
            if t == "boolean":
                if not isinstance(v, bool):
                    raise ValueError("must be true/false")
                val: Any = v
            elif t == "select":
                if v not in f["options"]:
                    raise ValueError(f"must be one of {f['options']}")
                val = v
            elif t == "integer":
                if isinstance(v, bool) or float(v) != int(float(v)):
                    raise ValueError("must be an integer")
                val = int(float(v))
            elif t == "number":
                if isinstance(v, bool):
                    raise ValueError("must be a number")
                val = float(v)
            else:
                val = str(v)
            if t in ("integer", "number"):
                if ("min" in f and val < f["min"]) or ("max" in f and val > f["max"]):
                    raise ValueError(f"must be within [{f.get('min')}, {f.get('max')}]")
        except (TypeError, ValueError) as e:
            raise DemoError(f"Invalid value for '{f['label']}' ({k}): {e}") from None
        out[k] = val
    return out


def _to_set(k: str, v: Any) -> str:
    return f"{k}={json.dumps(v) if isinstance(v, (bool, str)) else v}"


# ----------------------------------------------------------------------------------- run handle
class Run:
    def __init__(self, run_id: str, meta: Dict[str, Any], run_dir: Path):
        self.id, self.meta, self.run_dir = run_id, meta, run_dir
        self.proc: Optional[subprocess.Popen] = None
        self.stop_mode: Optional[str] = None  # None | "pause" | "stop"
        self.started = time.time()
        self.log_path: Path = Path(meta["log_path"])

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None


class TrainingManager:
    def __init__(self, root: Path = paths.PROJECT_ROOT):
        self.root = Path(root)
        self.runs_dir = self.root / "demo_runs"
        self.meta_dir = self.runs_dir / "meta"
        self.runs: Dict[str, Run] = {}
        self._lock = threading.Lock()

    # ---- helpers
    def active_id(self) -> Optional[str]:
        for r in self.runs.values():
            if r.alive:
                return r.id
        return None

    def get(self, run_id: str) -> Run:
        if run_id in self.runs:
            return self.runs[run_id]
        mp = self.meta_dir / f"{run_id}.json"  # runs from an earlier server session can still be monitored / resumed
        if mp.exists():
            meta = json.loads(mp.read_text())
            self.runs[run_id] = Run(run_id, meta, Path(meta["run_dir"]))
            return self.runs[run_id]
        raise DemoError(f"Unknown training run '{run_id}'")

    def run_for_dir(self, run_dir: Path) -> Optional[Run]:
        """Map a live run directory (e.g. from a LIVE TRAINING model id) back to its run handle, if known."""
        if self.meta_dir.exists():
            for mp in self.meta_dir.glob("*.json"):
                try:
                    meta = json.loads(mp.read_text())
                except json.JSONDecodeError:
                    continue
                if Path(meta["run_dir"]).resolve() == Path(run_dir).resolve():
                    return self.get(meta["run_id"])
        return None

    def _cfg(self, meta: Dict[str, Any]):
        return build_config(meta["algo"], meta["env"], seed=meta["seed"], kind="dev", name=meta["name"],
                            spec_overrides={"experiment": {"output_root": str(self.runs_dir)}}, set_overrides=meta["sets"])

    def _launch(self, run: Run, resume: bool) -> None:
        m = run.meta
        cmd = [sys.executable, str(PROJECT_CODE_ROOT / "scripts" / "train.py"), "--algo", m["algo"], "--env", m["env"], "--seed", str(m["seed"]), "--kind", "dev",
               "--name", m["name"], "--output-root", str(self.runs_dir)]
        for s in m["sets"]:
            cmd += ["--set", s]
        if resume:
            cmd.append("--resume")
        run.log_path.parent.mkdir(parents=True, exist_ok=True)
        log = open(run.log_path, "a", encoding="utf-8")
        log.write(f"--- {'RESUME' if resume else 'START'} {time.strftime('%H:%M:%S')} ---\n")
        log.flush()
        envv = dict(os.environ, PYTHONUNBUFFERED="1")
        half = str(max(1, (os.cpu_count() or 2) // 2))  # leave CPU for the dashboard
        envv.update(OMP_NUM_THREADS=half, MKL_NUM_THREADS=half)
        (run.run_dir / STOP_FILE).unlink(missing_ok=True)
        run.proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(PROJECT_CODE_ROOT), env=envv,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        run.stop_mode, run.started = None, time.time()

    # ---- commands
    def start(self, algo: str, env: str, config: Optional[Dict[str, Any]] = None, resume_run_id: Optional[str] = None) -> Run:
        with self._lock:
            if self.active_id():
                raise DemoError("A training run is already active. Pause or stop it first (one live run at a time keeps the demo responsive).")
            if resume_run_id:
                run = self.get(resume_run_id)
                if not (run.run_dir / "checkpoints" / "last.pt").exists():
                    raise DemoError("Nothing to resume: that run has no resumable checkpoint yet.")
                self._launch(run, resume=True)
                return run
            fields = config_fields(algo, env)
            values = validate_config_values(fields, config or {})
            defaults = {f["key"]: f["default"] for f in fields}
            merged = {**defaults, **values}
            seed = int(merged.pop("experiment.seed"))
            if seed in reserved_formal_seeds():
                raise DemoError(f"Seed {seed} is reserved for the formal benchmark. Use another seed (e.g. 3000).")
            total = int(merged["train.total_steps"])
            if int(merged["agent.learning_starts"]) > 0.8 * total:
                raise DemoError("Learning would barely start: 'Learning starts' must be below ~80% of the training steps.")
            sets = [_to_set(k, v) for k, v in merged.items() if k != "train.total_steps"]
            sets += [f"train.total_steps={total}", f"train.eval_interval={max(200, total // 8)}", f"train.log_interval={max(50, total // 100)}",
                     f"train.checkpoint_interval={max(500, total // 4)}", "evaluation.episodes=3", "evaluation.final_episodes=5"]
            run_id = "run-" + uuid.uuid4().hex[:8]
            meta = {"run_id": run_id, "algo": algo, "env": env, "seed": seed, "name": LIVE_PREFIX + run_id, "sets": sets, "total_steps": total,
                    "log_path": str(self.runs_dir / "logs" / f"{run_id}.log"), "created": time.time(), "config": {**defaults, **values}}
            try:
                cfg = self._cfg(meta)
            except ConfigError as e:
                raise DemoError(f"Invalid configuration: {e}") from None
            meta["run_dir"] = str(run_dir_for(cfg))
            meta["buffer_capacity"] = cfg.agent.buffer_capacity
            self.meta_dir.mkdir(parents=True, exist_ok=True)
            atomic_write_json(self.meta_dir / f"{run_id}.json", meta)  # kept OUTSIDE the run dir (the trainer needs that dir empty at start)
            run = Run(run_id, meta, Path(meta["run_dir"]))
            self.runs[run_id] = run
            self._launch(run, resume=False)
            return run

    def control(self, run_id: str, action: str) -> Run:
        run = self.get(run_id)
        if action == "resume":
            with self._lock:
                if run.alive:
                    raise DemoError("The run is already running.")
                if self.active_id():
                    raise DemoError("Another training run is active; stop it first.")
                if not (run.run_dir / "checkpoints" / "last.pt").exists():
                    raise DemoError("No resumable checkpoint exists for this run yet.")
                self._launch(run, resume=True)
            return run
        if action in ("pause", "stop"):
            if not run.alive:
                raise DemoError("The run is not running.")
            run.run_dir.mkdir(parents=True, exist_ok=True)
            (run.run_dir / STOP_FILE).write_text(f"{action} requested from dashboard")
            run.stop_mode = action
            return run
        raise DemoError(f"unknown control '{action}'")

    def shutdown(self, wait: float = 12.0) -> None:
        for r in self.runs.values():
            if r.alive:
                try:
                    (r.run_dir / STOP_FILE).write_text("server shutdown")
                    r.proc.wait(timeout=wait)
                except Exception:
                    r.proc.kill()

    # ---- status
    def event(self, run_id: str, log_state: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
        """TrainingEvent (camelCase) built ONLY from the run's real files. ``log_state`` = {'pos': byte offset} for streaming clients."""
        run = self.get(run_id)
        rd, meta = run.run_dir, run.meta
        manifest = read_manifest(rd) or {}
        rc = run.proc.poll() if run.proc else None
        prog: Dict[str, Any] = {}
        try:
            prog = json.loads(read_text_shared(rd / "progress.json"))
        except (OSError, json.JSONDecodeError):
            pass
        if run.proc is not None and rc is None:
            status = "starting" if not prog and time.time() - run.started < 25 else "running"
        elif run.proc is None:  # known from an earlier server session
            ms = manifest.get("status")
            status = {"completed": "completed", "interrupted": "paused", "failed": "failed"}.get(ms, "stopped" if prog else "failed")
        elif rc == 0 and manifest.get("status") == "completed":
            status = "completed"
        elif manifest.get("status") == "interrupted" or rc == 130:
            status = "paused" if run.stop_mode != "stop" else "stopped"
        else:
            status = "failed"
        tl = read_csv_rows(rd / "train_log.csv")[-1:] or [{}]
        eps = read_csv_rows(rd / "episodes.csv")[-20:]
        ev = read_csv_rows(rd / "eval.csv")[-1:] or [{}]

        def num(x):
            try:
                return float(x) if x not in ("", None) else None
            except ValueError:
                return None

        step = int(prog.get("global_step", 0))
        total = int(prog.get("total_steps", meta["total_steps"]))
        sps = num(tl[-1].get("steps_per_s"))
        rets = [float(r["return"]) for r in eps]
        event: Dict[str, Any] = {
            "source": "live" if status in ("starting", "running") else "recorded", "runId": run_id, "status": status, "step": step, "totalSteps": total,
            "episode": int(prog.get("episodes", len(eps))), "episodeReward": rets[-1] if rets else None, "movingAvg": float(np.mean(rets)) if rets else None,
            "loss": num(tl[-1].get("loss")), "epsilon": prog.get("epsilon"), "meanQ": num(tl[-1].get("mean_q")), "tdError": num(tl[-1].get("td_abs")),
            "gradNorm": num(tl[-1].get("grad_norm")), "stepsPerSec": sps,
            "bufferFill": min(1.0, int(prog.get("buffer_size", 0)) / max(1, meta.get("buffer_capacity", 1))) if prog else None,
            "evalReward": num(ev[-1].get("mean_return")), "elapsedSec": prog.get("elapsed_s"),
            "etaSec": (total - step) / sps if (sps and sps > 0 and status == "running") else None,
        }
        if manifest.get("error"):
            event["error"] = manifest["error"]
        if log_state is not None:
            try:
                with open(run.log_path, "r", encoding="utf-8", errors="replace") as f:
                    f.seek(log_state.get("pos", 0))
                    chunk = f.read()
                    log_state["pos"] = f.tell()
                event["log"] = [ln for ln in chunk.splitlines() if ln.strip()]
            except OSError:
                event["log"] = []
        return {k: v for k, v in event.items() if v is not None}
