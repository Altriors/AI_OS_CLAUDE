"""Live play sessions and fresh-evaluation helpers. Everything here executes the REAL environment and the REAL agent:
each step is  action = agent.greedy_action(obs);  obs, reward, ... = env.step(action);  frame = env.render()."""
from __future__ import annotations

import threading
import time
import traceback
from collections import deque
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import numpy as np
import torch

from ..envs import make_env, render_frame
from ..seeding import derive_seed, preserve_rng_state
from .inspector import ACTION_NAMES, obs_spec
from .registry import DemoError, LoadedModel
from .render import to_jpeg_b64


def q_values_of(agent, obs) -> List[float]:
    """Q-values of the policy the agent acts on (expected Q for Rainbow), computed in deterministic evaluation mode."""
    with agent.eval_mode(), torch.no_grad():
        q = agent.online.q_values(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
    return [float(v) for v in q[0]]


class Slot:
    """One agent in one environment instance."""

    EXPLORE_EPS = 0.05  # used when the session is started with greedy=False

    def __init__(self, loaded: LoadedModel, env_cfg, env_slug: str, greedy: bool = True, seed: int = 0):
        self.loaded, self.agent, self.env_slug = loaded, loaded.agent, env_slug
        self.greedy, self.rng = greedy, np.random.default_rng(derive_seed(seed, "demo_explore"))
        self.frame_sink: Optional[Callable[[np.ndarray, "Slot"], None]] = None
        self.env = make_env(env_cfg, render_mode="rgb_array")
        self.names = ACTION_NAMES.get(env_slug, [str(i) for i in range(self.env.action_space.n)])
        self.results: List[Dict[str, Any]] = []
        self.obs: Optional[np.ndarray] = None
        self.obs_prev: Optional[np.ndarray] = None
        self.last_reward, self.last_term, self.last_trunc, self.explored = 0.0, False, False, False
        self._clear()

    def _clear(self):
        self.ep_return, self.step_i, self.done, self.outcome = 0.0, 0, False, None
        self.action, self.q, self.consistent, self.frame_b64 = None, None, True, ""
        self.infer_ms: List[float] = []

    def begin(self, seed: int) -> None:
        self._clear()
        self.obs, _ = self.env.reset(seed=seed)
        self.obs_prev, self.last_reward, self.last_term, self.last_trunc, self.explored = self.obs, 0.0, False, False, False
        frame = render_frame(self.env)
        self.frame_b64 = to_jpeg_b64(frame)
        if self.frame_sink:
            self.frame_sink(frame, self)

    def advance(self) -> None:
        if self.done or self.obs is None:
            return
        t = time.perf_counter()
        action = self.agent.greedy_action(self.obs)  # the model's real prediction
        self.infer_ms.append((time.perf_counter() - t) * 1000.0)
        q = q_values_of(self.agent, self.obs)
        self.consistent = int(np.argmax(q)) == action
        self.explored = False
        if not self.greedy and self.rng.random() < self.EXPLORE_EPS:  # epsilon-greedy viewing mode (documented epsilon = 0.05)
            action, self.explored = int(self.rng.integers(self.env.action_space.n)), True
        self.obs_prev = self.obs
        obs_next, r, term, trunc, info = self.env.step(action)
        self.action, self.q, self.obs = action, q, obs_next
        self.last_reward, self.last_term, self.last_trunc = float(r), bool(term), bool(trunc)
        self.ep_return += float(r)
        self.step_i += 1
        frame = render_frame(self.env)
        self.frame_b64 = to_jpeg_b64(frame)
        if self.frame_sink:
            self.frame_sink(frame, self)
        if term or trunc:
            self.done = True
            self.outcome = "success" if info.get("is_success") else ("truncated (time limit)" if trunc else "failure")
            self.results.append({"return": float(info["episode_return"]), "length": int(info["episode_length"]), "success": bool(info["is_success"]),
                                 "infer_ms": float(np.mean(self.infer_ms))})

    def action_name_now(self) -> Optional[str]:
        return None if self.action is None else (self.names[self.action] if self.action < len(self.names) else str(self.action))

    def event(self, episode: int) -> Dict[str, Any]:
        """One WatchStep-like record: the observation the agent DECIDED on, its action and Q-values, and the step's outcome."""
        return {
            "episode": episode, "step": self.step_i, "observation": [float(x) for x in (self.obs_prev if self.obs_prev is not None else [])],
            "action": self.action, "actionName": self.action_name_now(), "qValues": self.q, "reward": self.last_reward if self.step_i else 0.0,
            "cumulativeReward": self.ep_return, "terminated": self.last_term and self.done, "truncated": self.last_trunc and self.done,
            "terminationReason": self.outcome, "frame": self.frame_b64, "episodeLength": self.step_i, "explored": self.explored,
            "modelBadge": self.loaded.badge, "modelLabel": self.loaded.label, "modelId": self.loaded.id,
        }

    def snapshot(self) -> Dict[str, Any]:
        lo = self.loaded
        return {
            "model_id": lo.id, "label": lo.label, "badge": lo.badge, "algo": lo.cfg.agent.algo, "step": self.step_i, "ep_return": self.ep_return,
            "action": self.action, "action_name": self.action_name_now(), "q_values": self.q,
            "obs": None if self.obs is None else [float(x) for x in self.obs], "done": self.done, "outcome": self.outcome, "frame": self.frame_b64,
            "results": self.results, "mean_infer_ms": float(np.mean(self.infer_ms)) if self.infer_ms else None, "greedy_matches_q_argmax": self.consistent,
            "n_quantum_parameters": lo.agent.n_quantum_parameters(), "n_parameters": lo.agent.n_parameters(),
        }

    def close(self):
        self.env.close()


class PlaySession:
    BASE_FPS = 20.0
    MAX_REC_FRAMES = 6000

    def __init__(self, sid: str, models: List[LoadedModel], env_slug: str, seed: int, episodes: int, fps: float, greedy: bool = True, paused: bool = False):
        if not models:
            raise DemoError("Select at least one model.")
        env_cfg = models[0].cfg.env
        for m in models[1:]:
            if m.cfg.env != env_cfg:
                raise DemoError("The selected models were trained with different environment settings; they cannot be compared under identical conditions.")
        self.sid, self.env_slug, self.seed, self.episodes = sid, env_slug, int(seed), int(episodes)
        self.fps = float(fps)
        self.slots = [Slot(m, env_cfg, env_slug, greedy, int(seed)) for m in models]
        self.events: Deque[Tuple[int, Dict[str, Any]]] = deque(maxlen=240)  # per-step events for streaming clients
        self._seq = 0
        self._rec = None  # StreamingRecorder while recording (frames go straight to disk)
        self._rec_n = 0
        self.rec_truncated = False
        for sl in self.slots:
            sl.frame_sink = self._on_frame
        self.episode = 0
        self.resets = 0
        self.status = "paused" if paused else "running"
        self.error: Optional[str] = None
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._paused = bool(paused)
        self._step_once = False
        self._reset_flag = False
        self._reset_full = False
        self._hold_until = 0.0
        self._phase = "play"
        self._thread = threading.Thread(target=self._run, daemon=True, name=f"play-{sid}")
        self._thread.start()

    def ep_seed(self) -> int:
        return derive_seed(self.seed, "demo_play", self.episode)

    # ---- recording
    def _on_frame(self, frame: np.ndarray, slot: "Slot") -> None:
        """Called with every real rendered frame; feeds the recorder (captioned) when recording is on."""
        rec = self._rec
        if rec is None:
            return
        if rec.n >= self.MAX_REC_FRAMES:
            self.rec_truncated = True
            return
        from .record import caption_frame
        rec.append(caption_frame(frame, slot.loaded.label, slot.loaded.badge, slot.loaded.cfg.env.name, self.episode + 1, self.episodes,
                                 slot.step_i, slot.ep_return, slot.action_name_now(), slot.q or []))

    def start_recording(self, out_base, fmt: str = "mp4", fps: int = 30) -> None:
        from .record import StreamingRecorder
        self._rec, self.rec_truncated = StreamingRecorder(out_base, fmt, fps), False

    def stop_recording(self) -> Dict[str, Any]:
        rec, self._rec = self._rec, None
        return rec.close() if rec is not None else {}

    @property
    def recording(self) -> bool:
        return self._rec is not None

    # ---- controls
    def pause(self):
        self._paused = True
        if self.status == "running":
            self.status = "paused"

    def resume(self):
        self._paused = False
        if self.status == "paused":
            self.status = "running"

    def reset(self, full: bool = False):
        self._reset_full = full
        self._reset_flag = True

    def step_once(self):
        self._step_once = True

    def set_fps(self, fps: float):
        self.fps = max(1.0, min(120.0, float(fps)))

    def stop(self):
        self._stop.set()
        if self.status != "finished":
            self.status = "stopped"
        self._thread.join(timeout=3)
        for s in self.slots:
            s.close()

    # ---- loop: phase "play" (all agents step in lock-step) -> "hold" (show final frames briefly) -> next round
    def _begin_round(self):
        for s in self.slots:
            s.begin(self.ep_seed())
        self._phase = "play"

    def _emit(self) -> None:
        for i, sl in enumerate(self.slots):
            self._seq += 1
            self.events.append((self._seq, {"slot": i, **sl.event(self.episode + 1)}))

    def events_since(self, seq: int) -> List[Tuple[int, Dict[str, Any]]]:
        with self._lock:
            return [e for e in self.events if e[0] > seq]

    def latest_event(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self.events[-1][1] if self.events else None

    def _run(self):
        try:
            with self._lock:
                self._begin_round()
                self._emit()  # step 0: the initial frame / observation
            while not self._stop.is_set():
                t0 = time.perf_counter()
                with self._lock:
                    if self._reset_flag:  # replay the SAME episode (same start state), or restart the session (full)
                        if self._reset_full:
                            self.episode = 0
                            self.status = "paused" if self._paused else "running"
                        self._begin_round()
                        self.resets += 1
                        self._reset_flag = False
                        self._emit()
                    elif self.status == "finished":
                        pass
                    elif self._phase == "hold":
                        if time.time() >= self._hold_until or self._step_once:
                            self._begin_round()
                            self._emit()
                    elif not self._paused or self._step_once:
                        for s in self.slots:
                            s.advance()
                        self._emit()
                        self._step_once = False
                        if all(s.done for s in self.slots):
                            self.episode += 1
                            if self.episode >= self.episodes:
                                self.status = "finished"
                            else:
                                self._phase, self._hold_until = "hold", time.time() + 0.9
                time.sleep(max(0.0, (1.0 / self.fps if self._phase == "play" else 0.03) - (time.perf_counter() - t0)))
        except Exception as e:  # surface problems in the UI instead of dying silently
            self.status, self.error = "error", f"{type(e).__name__}: {e}"
            traceback.print_exc()

    def state(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "sid": self.sid, "status": self.status, "error": self.error, "env": self.env_slug, "seed": self.seed, "fps": self.fps,
                "episode": min(self.episode + 1, self.episodes), "episodes": self.episodes, "episode_seed": self.ep_seed(), "resets": self.resets,
                "obs_names": [o["name"] for o in obs_spec(self.env_slug)], "slots": [s.snapshot() for s in self.slots],
            }


# ----------------------------------------------------------------------------------- fresh evaluation (headless)
def evaluate_with_timing(agent, env, seeds, progress=None) -> Dict[str, Any]:
    returns, lengths, succ, infer = [], [], [], []
    t_start = time.perf_counter()
    with preserve_rng_state(), agent.eval_mode():
        for i, s in enumerate(seeds):
            obs, _ = env.reset(seed=int(s))
            done, info = False, {}
            while not done:
                t = time.perf_counter()
                a = agent.greedy_action(obs)
                infer.append((time.perf_counter() - t) * 1000.0)
                obs, _, term, trunc, info = env.step(a)
                done = bool(term or trunc)
            returns.append(float(info["episode_return"])); lengths.append(int(info["episode_length"])); succ.append(bool(info["is_success"]))
            if progress:
                progress(i + 1)
    return {"returns": returns, "lengths": lengths, "success": succ, "mean_return": float(np.mean(returns)), "std_return": float(np.std(returns)),
            "success_rate": float(np.mean(succ)), "mean_length": float(np.mean(lengths)), "infer_ms_mean": float(np.mean(infer)),
            "wall_s": time.perf_counter() - t_start, "seeds": [int(s) for s in seeds]}


def run_eval_job(job: Dict[str, Any], models: List[LoadedModel], episodes: int, seed: int) -> None:
    try:
        env_cfg = models[0].cfg.env
        for m in models[1:]:
            if m.cfg.env != env_cfg:
                raise DemoError("The selected models were trained with different environment settings; cannot evaluate under identical conditions.")
        seeds = [derive_seed(seed, "demo_eval", i) for i in range(episodes)]  # identical start states for every model
        total = len(models) * episodes
        done_so_far = [0]
        for m in models:
            env = make_env(env_cfg)
            base = done_so_far[0]
            res = evaluate_with_timing(m.agent, env, seeds, progress=lambda k, base=base: job.update(progress=(base + k) / total))
            env.close()
            done_so_far[0] += episodes
            job["results"].append({"model_id": m.id, "label": m.label, "badge": "NEW EVALUATION", "model_badge": m.badge, **res})
        job["status"] = "done"
    except Exception as e:
        job["status"], job["error"] = "error", f"{type(e).__name__}: {e}"
