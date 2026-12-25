"""Shared training pipeline used by every algorithm (DQN, Double DQN, HQDQN, Rainbow).

Run directory layout (``outputs/<kind>/<name>/<env_slug>/<algo>/seed_<n>/``):
  config.yaml          resolved configuration            episodes.csv   one row per finished training episode
  train_log.csv        learner statistics                eval.csv       periodic evaluation (fixed seeds)
  final_eval.json      final evaluation (last & best)    run_manifest.json  status, metadata, file checksums
  checkpoints/last.pt  FULL resumable checkpoint         checkpoints/best.pt  model-only (best periodic eval)
"""
from __future__ import annotations

import json
import shutil
import signal
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from .agents import build_agent
from .checkpoint import CheckpointError, full_payload, load_checkpoint, model_payload, save_checkpoint
from .config import Config, config_hash, env_slug_of, is_canonical, reserved_formal_seeds, run_dir_for, save_config, seed_is_reserved_for
from .envs import env_dims, make_env
from .evaluation import evaluate_agent
from .io_utils import (LOCK_NAME, MANIFEST_NAME, RunLock, atomic_write_json, hash_run_files, read_manifest,
                       software_info, write_manifest)
from .metrics import EPISODE_FIELDS, EVAL_FIELDS, TRAIN_FIELDS, CsvLogger, read_csv_rows, truncate_csv_after_step
from .seeding import derive_seed, get_rng_state, seed_everything, set_rng_state


STOP_FILE = "STOP"  # create this file in the run directory to request a graceful stop (portable, used by the dashboard)
STOP_POLL_STEPS = 25


class RunExistsError(RuntimeError):
    pass


class AuthorizationError(RuntimeError):
    pass


def check_authorization(cfg: Config, authorize_formal: bool, config_dir: Optional[Path] = None) -> None:
    """Formal runs need explicit authorization; non-formal runs may never consume reserved formal seeds."""
    x = cfg.experiment
    if x.kind == "formal":
        if not authorize_formal:
            raise AuthorizationError("Formal benchmark runs require explicit authorization (--authorize-formal).")
    elif seed_is_reserved_for(x.kind, x.name, x.seed, config_dir):
        raise AuthorizationError(
            f"Seed {x.seed} is reserved for the formal benchmark; use a different seed for '{x.kind}' runs."
        )


def resolve_device(cfg: Config) -> str:
    import torch
    d = cfg.experiment.device
    if d == "auto":
        d = "cuda" if (torch.cuda.is_available() and cfg.agent.algo != "hqdqn") else "cpu"
    if d == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("experiment.device=cuda requested but CUDA is not available")
    return d


class Trainer:
    def __init__(self, cfg: Config, run_dir: Optional[Path] = None, resume: bool = False, overwrite: bool = False,
                 break_lock: bool = False, authorize_formal: bool = False, verbose: bool = True,
                 config_dir: Optional[Path] = None):
        self.cfg = cfg
        self.run_dir = Path(run_dir) if run_dir else run_dir_for(cfg)
        self.resume, self.overwrite, self.break_lock = resume, overwrite, break_lock
        self.verbose = verbose
        check_authorization(cfg, authorize_formal, config_dir)
        self.global_step = 0
        self.episode_idx = 0
        self.best_eval_return: Optional[float] = None
        self.best_eval_step: Optional[int] = None
        self.time = {"train": 0.0, "eval": 0.0, "io": 0.0}
        self.resume_steps: list = []
        self.resumed_without_replay = False
        self._mark = time.perf_counter()
        self._stop_requested = False

    # ------------------------------------------------------------------ utilities
    def _log(self, msg: str) -> None:
        line = f"[{self.cfg.agent.algo}|{self.cfg.env.name}|seed {self.cfg.experiment.seed}] {msg}"
        if self.verbose:
            print(line, flush=True)
        try:
            with open(self.run_dir / "run.log", "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass

    def _tick(self, bucket: str) -> None:
        now = time.perf_counter()
        self.time[bucket] += now - self._mark
        self._mark = now

    def _train_time_now(self) -> float:
        return self.time["train"] + (time.perf_counter() - self._mark)

    def _elapsed_total(self) -> float:
        return sum(self.time.values()) + (time.perf_counter() - self._mark)

    def _trainer_state(self) -> Dict[str, Any]:
        return {"global_step": self.global_step, "episode_idx": self.episode_idx, "best_eval_return": self.best_eval_return,
                "best_eval_step": self.best_eval_step, "time": dict(self.time), "resume_steps": list(self.resume_steps)}

    # ------------------------------------------------------------------ manifest
    def _manifest(self, status: str, **extra: Any) -> Dict[str, Any]:
        cfg = self.cfg
        m = read_manifest(self.run_dir) or {}
        m.update({
            "status": status, "algo": cfg.agent.algo, "env": cfg.env.name, "env_slug": env_slug_of(cfg.env.name),
            "seed": cfg.experiment.seed, "kind": cfg.experiment.kind, "experiment_name": cfg.experiment.name, "arm": cfg.experiment.arm,
            "config_hash": config_hash(cfg), "canonical_algorithm": is_canonical(cfg),
            "total_steps_budget": cfg.train.total_steps, "env_steps": self.global_step,
            "gradient_updates": getattr(self, "agent", None).update_steps if hasattr(self, "agent") else 0,
            "episodes": self.episode_idx, "n_parameters": getattr(self, "n_params", None),
            "n_trainable_parameters": getattr(self, "n_trainable", None), "n_quantum_parameters": getattr(self, "n_quantum", None),
            "audit": getattr(self, "audit", None),
            "runtime_seconds": {k: round(v, 3) for k, v in self.time.items()} | {"total": round(self._elapsed_total(), 3)},
            "resume_steps": list(self.resume_steps), "resumed_without_replay": self.resumed_without_replay,
            "software": software_info(), "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        })
        m.setdefault("created_at", m["updated_at"])
        m.update(extra)
        return m

    # ------------------------------------------------------------------ run-dir state
    def _prepare_dir(self) -> bool:
        """Returns True when continuing from an existing checkpoint."""
        d = self.run_dir
        manifest = read_manifest(d)
        entries = [p for p in d.iterdir() if p.name != LOCK_NAME] if d.exists() else []
        last = d / "checkpoints" / "last.pt"
        if not entries:
            return False
        if manifest and manifest.get("status") == "completed":
            if not self.overwrite:
                raise RunExistsError(f"Run already completed: {d}. Use --overwrite to discard it and start over.")
        elif self.resume and not self.overwrite:
            if not last.exists():
                raise RunExistsError(f"--resume requested but no checkpoint exists at {last}")
            return True
        elif not self.overwrite:
            raise RunExistsError(f"Run directory is not empty: {d}. Use --resume to continue or --overwrite to discard it.")
        if manifest is None:
            raise RunExistsError(f"Refusing to delete {d}: it has no {MANIFEST_NAME}, so it is not a recognised run directory.")
        for p in entries:  # explicit --overwrite of a recognised run directory only
            shutil.rmtree(p) if p.is_dir() else p.unlink()
        return False

    # ------------------------------------------------------------------ main entry
    def run(self) -> Dict[str, Any]:
        with RunLock(self.run_dir, self.break_lock):
            resuming = self._prepare_dir()
            return self._run_locked(resuming)

    def _run_locked(self, resuming: bool) -> Dict[str, Any]:
        cfg = self.cfg
        tr, ev = cfg.train, cfg.evaluation
        seed_everything(cfg.experiment.seed)
        self.env = make_env(cfg.env)
        self.eval_env = make_env(cfg.env)
        obs_dim, n_actions = env_dims(self.env)
        self.agent = build_agent(cfg, obs_dim, n_actions, resolve_device(cfg))
        self.n_params = self.agent.n_parameters()
        self.n_trainable, self.n_quantum = self.agent.n_trainable_parameters(), self.agent.n_quantum_parameters()
        self.audit = self.agent.audit()  # structural/functional description of what was really built (before any restore)
        (self.run_dir / STOP_FILE).unlink(missing_ok=True)  # a stale stop request must not stop a fresh start
        ckpt_dir = self.run_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        if resuming:
            payload = load_checkpoint(ckpt_dir / "last.pt")
            if payload["config_hash"] != config_hash(cfg):
                raise CheckpointError("Configuration differs from the one stored in the checkpoint; cannot resume.")
            self.agent.load_state_dict(payload["agent"])
            st = payload["trainer"]
            self.global_step, self.episode_idx = int(st["global_step"]), int(st["episode_idx"])
            self.best_eval_return, self.best_eval_step = st["best_eval_return"], st["best_eval_step"]
            self.time = dict(st["time"])
            self.resume_steps = list(st["resume_steps"]) + [self.global_step]
            self.resumed_without_replay = payload["agent"].get("replay") is None
            set_rng_state(payload["rng"])
            for name in ("episodes.csv", "train_log.csv", "eval.csv"):
                truncate_csv_after_step(self.run_dir / name, self.global_step)
            self._log(f"RESUMED at step {self.global_step} (replay {'restored' if not self.resumed_without_replay else 'NOT saved: warm-up repeats'})")
        else:
            save_config(cfg, self.run_dir / "config.yaml")

        self.ep_log = CsvLogger(self.run_dir / "episodes.csv", EPISODE_FIELDS)
        self.tr_log = CsvLogger(self.run_dir / "train_log.csv", TRAIN_FIELDS)
        self.ev_log = CsvLogger(self.run_dir / "eval.csv", EVAL_FIELDS)
        self._mark = time.perf_counter()
        write_manifest(self.run_dir, self._manifest("running"))
        prev_handler = self._install_sigint_handler()
        try:
            if not resuming:
                self._periodic_eval()  # step-0 baseline
            elif self.global_step > 0 and self.global_step % tr.eval_interval == 0:
                logged = {int(float(r["global_step"])) for r in read_csv_rows(self.run_dir / "eval.csv")}
                if self.global_step not in logged:  # interrupted right before this step's evaluation: do it now
                    self._periodic_eval()
            self._train_loop()
            return self._finish()
        except KeyboardInterrupt:
            self._tick("train")
            self._save_last()
            write_manifest(self.run_dir, self._manifest("interrupted"))
            self._write_progress(status="interrupted")
            self._log("interrupted; resumable checkpoint written (use --resume)")
            raise
        except BaseException as exc:
            write_manifest(self.run_dir, self._manifest("failed", error=f"{type(exc).__name__}: {exc}",
                                                        traceback=traceback.format_exc()[-4000:]))
            raise
        finally:
            if prev_handler is not None:
                signal.signal(signal.SIGINT, prev_handler)
            for lg in (self.ep_log, self.tr_log, self.ev_log):
                lg.close()
            self.env.close()
            self.eval_env.close()

    def _install_sigint_handler(self):
        """Ctrl-C finishes the current environment step, then checkpoints at a consistent point (second Ctrl-C aborts)."""
        if threading.current_thread() is not threading.main_thread():
            return None

        def handler(signum, frame):
            if self._stop_requested:
                raise KeyboardInterrupt
            self._stop_requested = True
            self._log("Ctrl-C received: finishing the current step, then saving a resumable checkpoint (press again to abort at once)")

        return signal.signal(signal.SIGINT, handler)

    # ------------------------------------------------------------------ loop
    def _train_loop(self) -> None:
        cfg, agent, env = self.cfg, self.agent, self.env
        a, tr = cfg.agent, cfg.train
        seed = cfg.experiment.seed
        obs, _ = env.reset(seed=derive_seed(seed, "train_env", self.episode_idx))
        ep_len = 0
        acc: Dict[str, float] = {}
        n_upd = 0
        last_log_step, last_log_time = self.global_step, self._train_time_now()
        while self.global_step < tr.total_steps:
            action = agent.select_action(obs)
            next_obs, reward, term, trunc, info = env.step(action)
            agent.observe(obs, action, reward, next_obs, bool(term), bool(trunc))
            self.global_step += 1
            ep_len += 1
            obs = next_obs
            if agent.is_warm() and agent.env_steps % a.train_freq == 0:
                for _ in range(a.gradient_steps):
                    m = agent.update()
                    if m:
                        n_upd += 1
                        for k, v in m.items():
                            acc[k] = acc.get(k, 0.0) + v
            if term or trunc:
                self.ep_log.write({
                    "episode": self.episode_idx, "global_step": self.global_step, "return": info["episode_return"],
                    "length": info["episode_length"], "success": int(info["is_success"]),
                    "landed": int(info["landed"]) if "landed" in info else "", "epsilon": round(agent.epsilon(), 6),
                    "wall_time_s": round(self._elapsed_total(), 3),
                })
                self.episode_idx += 1
                obs, _ = env.reset(seed=derive_seed(seed, "train_env", self.episode_idx))
                ep_len = 0
            if self.global_step % STOP_POLL_STEPS == 0 and (self.run_dir / STOP_FILE).exists():
                if not self._stop_requested:
                    self._log("STOP file found: finishing the current step, then saving a resumable checkpoint")
                self._stop_requested = True
            if self.global_step % tr.log_interval == 0:
                now = self._train_time_now()
                row = {"global_step": self.global_step, "updates": agent.update_steps, "epsilon": round(agent.epsilon(), 6),
                       "beta": agent.beta() if agent.beta() is not None else "", "buffer_size": len(agent.buffer),
                       "steps_per_s": round((self.global_step - last_log_step) / max(now - last_log_time, 1e-9), 2)}
                for k in ("loss", "mean_q", "td_abs", "priority_kl", "grad_norm"):
                    row[k] = acc[k] / n_upd if n_upd and k in acc else ""
                self.tr_log.write(row)
                acc, n_upd, last_log_step, last_log_time = {}, 0, self.global_step, now
                self._write_progress(row)
            if self.global_step % cfg.train.eval_interval == 0:
                self._periodic_eval()
            if self.global_step % tr.checkpoint_interval == 0:
                self._tick("train")
                self._save_last()
                self._tick("io")
            if self._stop_requested:
                raise KeyboardInterrupt
        self._tick("train")

    # ------------------------------------------------------------------ evaluation / checkpoints
    def _periodic_eval(self) -> None:
        cfg, ev = self.cfg, self.cfg.evaluation
        self._tick("train")
        seeds = [derive_seed(cfg.experiment.seed, "eval_env", i) for i in range(ev.episodes)]
        res = evaluate_agent(self.agent, self.eval_env, seeds, ev.epsilon, eps_seed=derive_seed(cfg.experiment.seed, "eval_eps", self.global_step))
        self.ev_log.write({
            "global_step": self.global_step, "n_episodes": ev.episodes, "mean_return": res["mean_return"], "std_return": res["std_return"],
            "success_rate": res["success_rate"], "mean_length": res["mean_length"], "landed_rate": res.get("landed_rate", ""),
            "returns": ";".join(f"{r:.6g}" for r in res["returns"]),
        })
        if self.best_eval_return is None or res["mean_return"] > self.best_eval_return:
            self.best_eval_return, self.best_eval_step = res["mean_return"], self.global_step
            save_checkpoint(self.run_dir / "checkpoints" / "best.pt",
                            model_payload(cfg, self.agent, {"global_step": self.global_step, "eval_mean_return": res["mean_return"]}))
        self._write_snapshot()
        self._write_progress()
        self._log(f"step {self.global_step}: eval mean_return={res['mean_return']:.3f} success={res['success_rate']:.2f}")
        self._tick("eval")

    def _write_progress(self, row: Dict[str, Any] | None = None, status: str = "running") -> None:
        """Small atomic JSON file that the dashboard (or any monitor) polls."""
        last = {}
        try:
            eps = read_csv_rows(self.run_dir / "episodes.csv")
            if eps:
                last = {"last_return": float(eps[-1]["return"]), "last_length": int(float(eps[-1]["length"]))}
        except (OSError, ValueError, KeyError):
            pass
        atomic_write_json(self.run_dir / "progress.json", {
            "global_step": self.global_step, "total_steps": self.cfg.train.total_steps, "episodes": self.episode_idx,
            "elapsed_s": round(self._elapsed_total(), 2), "epsilon": round(self.agent.epsilon(), 6),
            "updates": self.agent.update_steps, "buffer_size": len(self.agent.buffer),
            "loss": (row or {}).get("loss", ""), "best_eval_return": self.best_eval_return, "status": status, **last,
        })

    def _write_snapshot(self) -> None:
        """Model-only snapshot of the CURRENT policy (used for live preview during training; never used to resume)."""
        save_checkpoint(self.run_dir / "checkpoints" / "latest_model.pt",
                        model_payload(self.cfg, self.agent, {"global_step": self.global_step, "snapshot": True}))

    def _save_last(self) -> None:
        payload = full_payload(self.cfg, self.agent, self._trainer_state(), get_rng_state(),
                               include_replay=self.cfg.train.save_replay_in_checkpoint)
        save_checkpoint(self.run_dir / "checkpoints" / "last.pt", payload)

    def _finish(self) -> Dict[str, Any]:
        cfg, ev = self.cfg, self.cfg.evaluation
        self._tick("io")
        self._save_last()
        self._tick("io")
        seeds = [derive_seed(cfg.experiment.seed, "final_eval", i) for i in range(ev.final_episodes)]
        eps_seed = derive_seed(cfg.experiment.seed, "final_eval_eps")
        final = {"last": evaluate_agent(self.agent, self.eval_env, seeds, ev.epsilon, eps_seed), "best": None, "best_info": None}
        best_path = self.run_dir / "checkpoints" / "best.pt"
        if best_path.exists():
            bp = load_checkpoint(best_path)
            tmp_agent = build_agent(cfg, *env_dims(self.env), resolve_device(cfg))
            tmp_agent.load_model_state_dict(bp["model"])
            final["best"] = evaluate_agent(tmp_agent, self.eval_env, seeds, ev.epsilon, eps_seed)
            final["best_info"] = bp["meta"]
        final["primary_checkpoint"] = "last"
        final["inference"] = measure_inference(self.agent)
        atomic_write_json(self.run_dir / "final_eval.json", final)
        self._tick("eval")
        files = hash_run_files(self.run_dir, ["config.yaml", "episodes.csv", "train_log.csv", "eval.csv", "final_eval.json",
                                              "checkpoints/last.pt", "checkpoints/best.pt"])
        write_manifest(self.run_dir, self._manifest("completed", files=files, finished_at=time.strftime("%Y-%m-%dT%H:%M:%S")))
        self._write_progress(status="completed")  # progress.json is a monitoring aid only (not part of the verified file set)
        self._log(f"completed: final(last) mean_return={final['last']['mean_return']:.3f} success_rate={final['last']['success_rate']:.2f}")
        return read_manifest(self.run_dir) or {}


def measure_inference(agent, n_single: int = 60, n_batch: int = 10, batch: int = 64) -> Dict[str, Any]:
    """CPU inference latency of the greedy policy on real observations from the replay buffer (RNG state preserved)."""
    import torch
    from .seeding import preserve_rng_state
    n = len(agent.buffer)
    obs = agent.buffer.obs[: max(n, 1)]
    if n == 0:
        obs = np.zeros((1, agent.obs_dim), np.float32)
    with preserve_rng_state():
        for i in range(3):  # warm-up
            agent.greedy_action(obs[i % len(obs)])
        times = []
        for i in range(n_single):
            t = time.perf_counter()
            agent.greedy_action(obs[i % len(obs)])
            times.append((time.perf_counter() - t) * 1000.0)
        xb = torch.as_tensor(obs[np.arange(batch) % len(obs)], dtype=torch.float32)
        bt = []
        with agent.eval_mode(), torch.no_grad():
            agent.online.q_values(xb)
            for _ in range(n_batch):
                t = time.perf_counter()
                agent.online.q_values(xb)
                bt.append((time.perf_counter() - t) * 1000.0)
    return {"per_action_ms_mean": float(np.mean(times)), "per_action_ms_p95": float(np.percentile(times, 95)),
            f"batch{batch}_ms_mean": float(np.mean(bt)), "n_single": n_single, "device": str(agent.device),
            "note": "wall-clock on the machine that ran training; for hybrid models this includes classical simulation of the circuit"}


def run_training(cfg: Config, **kwargs: Any) -> Dict[str, Any]:
    return Trainer(cfg, **kwargs).run()
