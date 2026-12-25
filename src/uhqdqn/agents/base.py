"""Common agent interface and the shared value-based learning machinery."""
from __future__ import annotations

import contextlib
from abc import ABC, abstractmethod
from typing import Any, Dict, Iterator, Optional, Tuple

import numpy as np
import torch
from torch import nn

from ..config import Config
from ..models import build_model
from ..replay import NStepAccumulator, PrioritizedReplayBuffer, UniformReplayBuffer
from ..seeding import derive_seed


class BaseAgent(ABC):
    """Interface used by the trainer/evaluator. Algorithms differ only in how they act, learn and checkpoint."""

    algo: str = "base"
    env_steps: int = 0
    update_steps: int = 0

    @abstractmethod
    def select_action(self, obs: np.ndarray) -> int:
        """Behaviour policy used while training (includes exploration)."""

    @abstractmethod
    def greedy_action(self, obs: np.ndarray) -> int:
        """Deterministic evaluation action (no exploration; never mutates agent/RNG state)."""

    @abstractmethod
    def observe(self, obs, action, reward, next_obs, terminated: bool, truncated: bool) -> None: ...

    @abstractmethod
    def update(self) -> Optional[Dict[str, float]]:
        """One gradient update; returns metrics, or None while the replay buffer is still warming up."""

    @abstractmethod
    def is_warm(self) -> bool: ...

    @abstractmethod
    def state_dict(self, include_replay: bool = True) -> Dict[str, Any]: ...

    @abstractmethod
    def load_state_dict(self, state: Dict[str, Any]) -> None: ...

    @abstractmethod
    def model_state_dict(self) -> Dict[str, Any]: ...

    @abstractmethod
    def load_model_state_dict(self, state: Dict[str, Any]) -> None: ...

    @abstractmethod
    def eval_mode(self) -> contextlib.AbstractContextManager: ...


def build_optimizer(cfg: Config, params) -> torch.optim.Optimizer:
    a = cfg.agent
    if a.optimizer == "adam":
        return torch.optim.Adam(params, lr=a.lr, eps=a.optimizer_eps, weight_decay=a.weight_decay)
    if a.optimizer == "adamw":
        return torch.optim.AdamW(params, lr=a.lr, eps=a.optimizer_eps, weight_decay=a.weight_decay)
    return torch.optim.RMSprop(params, lr=a.lr, eps=a.optimizer_eps, weight_decay=a.weight_decay)


class ValueBasedAgent(BaseAgent):
    """Shared implementation: replay, n-step, epsilon schedule, target network, optimizer, checkpoint state.

    Subclasses implement ``_loss(batch)`` returning (loss, per-sample priorities, extra metrics).
    """

    def __init__(self, cfg: Config, obs_dim: int, n_actions: int, device: str = "cpu"):
        self.cfg, self.obs_dim, self.n_actions = cfg, obs_dim, n_actions
        self.device = torch.device(device)
        a = cfg.agent
        self.rng = np.random.default_rng(derive_seed(cfg.experiment.seed, "agent_rng"))
        with torch.random.fork_rng(devices=[]):  # init independent of (and without disturbing) global RNG
            torch.manual_seed(derive_seed(cfg.experiment.seed, "model_init"))
            self.online = build_model(cfg, obs_dim, n_actions).to(self.device)
            self.target = build_model(cfg, obs_dim, n_actions).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.optimizer = build_optimizer(cfg, self.online.parameters())
        if a.prioritized:
            self.buffer = PrioritizedReplayBuffer(a.buffer_capacity, obs_dim, a.per.alpha, a.per.eps)
        else:
            self.buffer = UniformReplayBuffer(a.buffer_capacity, obs_dim)
        self.nstep = NStepAccumulator(a.n_step, a.gamma)
        self.env_steps = 0
        self.update_steps = 0

    # ---- helpers -------------------------------------------------------------------------
    def n_parameters(self) -> int:
        return int(sum(p.numel() for p in self.online.parameters()))

    def n_trainable_parameters(self) -> int:
        return int(sum(p.numel() for p in self.online.parameters() if p.requires_grad))

    def n_quantum_parameters(self) -> int:
        fn = getattr(self.online, "quantum_parameter_count", None)
        return int(fn()) if fn else 0

    def audit(self) -> Dict[str, Any]:
        """Describe what was *actually constructed* (object types, structure, functional probes), not what flags say.

        Must be called right after construction (before loading a checkpoint): probes may draw noise from the global RNG
        (restored afterwards) and run on dummy tensors only.
        """
        from ..seeding import preserve_rng_state
        net = self.online
        info: Dict[str, Any] = {
            "algo": self.cfg.agent.algo, "agent_class": type(self).__name__, "network_class": type(net).__name__,
            "replay_buffer_class": type(self.buffer).__name__, "prioritized_replay": type(self.buffer).__name__ == "PrioritizedReplayBuffer",
            "nstep_window": self.nstep.n, "nstep_gamma": self.nstep.gamma,
            "dueling_streams_present": hasattr(net, "value") and hasattr(net, "advantage"),
            "noisy_layers": sum(type(m).__name__ == "NoisyLinear" for m in net.modules()),
            "n_parameters": self.n_parameters(), "n_trainable_parameters": self.n_trainable_parameters(),
            "n_quantum_parameters": self.n_quantum_parameters(),
        }
        info["n_classical_parameters"] = info["n_parameters"] - info["n_quantum_parameters"]
        qlayers = [m for m in net.modules() if type(m).__name__ == "QuantumLayer"]
        if qlayers:
            q = qlayers[0]
            info.update(quantum_circuit={"n_qubits": q.n_qubits, "n_layers": q.n_layers, "ansatz": q.ansatz, "diff_method": q.diff_method,
                                         "embedding_rotation": q.embedding_rotation, "reupload": q.reupload, "measurement": q.measurement,
                                         "n_circuits": len(qlayers), "weights_trainable": all(m.q_weights.requires_grad for m in qlayers),
                                         "simulator": "pennylane default.qubit (classical simulation)"})
        with preserve_rng_state():
            info.update(self._audit_probes())
        return info

    def _audit_probes(self) -> Dict[str, Any]:
        return {}

    def epsilon(self) -> float:
        a = self.cfg.agent
        frac = min(1.0, self.env_steps / a.epsilon_decay_steps)
        return a.epsilon_start + frac * (a.epsilon_end - a.epsilon_start)

    def beta(self) -> Optional[float]:
        a = self.cfg.agent
        if not a.prioritized:
            return None
        frac = min(1.0, self.update_steps / a.per.beta_steps)
        return a.per.beta_start + frac * (1.0 - a.per.beta_start)

    def is_warm(self) -> bool:
        a = self.cfg.agent
        return len(self.buffer) >= max(a.learning_starts, a.batch_size)

    def _argmax_q(self, obs: np.ndarray) -> int:
        with torch.no_grad():
            x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            return int(self.online.q_values(x).argmax(dim=1).item())

    @contextlib.contextmanager
    def eval_mode(self) -> Iterator[None]:
        was = self.online.training
        self.online.eval()
        try:
            yield
        finally:
            self.online.train(was)

    # ---- acting --------------------------------------------------------------------------
    def select_action(self, obs: np.ndarray) -> int:
        a = self.cfg.agent
        if not self.is_warm():  # warm-up (new OR resumed-without-buffer training): uniform random actions
            return int(self.rng.integers(self.n_actions))
        if a.noisy:  # exploration comes from parametric noise, resampled every step
            self.online.reset_noise()
            return self._argmax_q(obs)
        if self.rng.random() < self.epsilon():
            return int(self.rng.integers(self.n_actions))
        return self._argmax_q(obs)

    def greedy_action(self, obs: np.ndarray) -> int:
        with self.eval_mode():
            return self._argmax_q(obs)

    # ---- learning ------------------------------------------------------------------------
    def observe(self, obs, action, reward, next_obs, terminated: bool, truncated: bool) -> None:
        self.env_steps += 1
        for tr in self.nstep.push(obs, action, reward, next_obs, terminated, truncated):
            self.buffer.add(*tr)

    def _tensors(self, batch):
        d = self.device
        f = lambda x: torch.as_tensor(x, dtype=torch.float32, device=d)  # noqa: E731
        return dict(
            obs=f(batch.obs), next_obs=f(batch.next_obs), rewards=f(batch.rewards), terminated=f(batch.terminated),
            discounts=f(batch.discounts), weights=f(batch.weights),
            actions=torch.as_tensor(batch.actions, dtype=torch.int64, device=d),
        )

    def _loss(self, t: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
        raise NotImplementedError

    def update(self) -> Optional[Dict[str, float]]:
        if not self.is_warm():
            return None
        a = self.cfg.agent
        batch = self.buffer.sample(a.batch_size, self.rng, self.beta())
        self.online.train()
        loss, priorities, extra = self._loss(self._tensors(batch))
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if a.grad_clip_norm is not None:
            gn = nn.utils.clip_grad_norm_(self.online.parameters(), a.grad_clip_norm)
        else:
            gn = torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in self.online.parameters() if p.grad is not None))
        self.optimizer.step()
        if a.prioritized:
            self.buffer.update_priorities(batch.indices, priorities.detach().cpu().numpy())
        self.update_steps += 1
        self._maybe_sync_target()
        metrics = {"loss": float(loss.item()), "grad_norm": float(gn)}
        metrics.update(extra)
        return metrics

    # ---- target network ------------------------------------------------------------------
    def hard_sync_target(self) -> None:
        self.target.load_state_dict(self.online.state_dict())

    def soft_sync_target(self, tau: float) -> None:
        with torch.no_grad():
            for tp, p in zip(self.target.parameters(), self.online.parameters()):
                tp.mul_(1.0 - tau).add_(p.detach(), alpha=tau)

    def _maybe_sync_target(self) -> None:
        tu = self.cfg.agent.target_update
        if self.update_steps % tu.interval == 0:
            if tu.mode == "hard":
                self.hard_sync_target()
            else:
                self.soft_sync_target(tu.tau)

    # ---- checkpoint state ----------------------------------------------------------------
    def model_state_dict(self) -> Dict[str, Any]:
        return {"online": self.online.state_dict()}

    def load_model_state_dict(self, state: Dict[str, Any]) -> None:
        self.online.load_state_dict(state["online"])
        self.hard_sync_target()

    def state_dict(self, include_replay: bool = True) -> Dict[str, Any]:
        s: Dict[str, Any] = {
            "online": self.online.state_dict(), "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict(), "env_steps": self.env_steps, "update_steps": self.update_steps,
            "agent_rng": self.rng.bit_generator.state,
        }
        s["replay"] = self.buffer.state_dict() if include_replay else None
        return s

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.online.load_state_dict(state["online"])
        self.target.load_state_dict(state["target"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.env_steps, self.update_steps = int(state["env_steps"]), int(state["update_steps"])
        self.rng.bit_generator.state = state["agent_rng"]
        if state.get("replay") is not None:
            self.buffer.load_state_dict(state["replay"])
        self.nstep.clear()  # an in-flight n-step window is discarded (the interrupted episode is abandoned)
