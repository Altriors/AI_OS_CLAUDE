"""Model factory: builds the Q-network for the configured network family."""
from __future__ import annotations

from torch import nn

from ..config import Config, ConfigError
from .mlp import MLPQNetwork
from .quantum import ClassicalBottleneckQNetwork, HybridQuantumQNetwork
from .rainbow import RainbowNetwork


def build_model(cfg: Config, obs_dim: int, n_actions: int) -> nn.Module:
    a, q = cfg.agent, cfg.quantum
    if a.network == "classical":
        return MLPQNetwork(obs_dim, n_actions, a.hidden_sizes, dueling=a.dueling)
    if a.network in ("quantum", "classical_bottleneck"):
        kw = dict(post_hidden=q.post_hidden, measurement=q.measurement, dueling=a.dueling, dueling_placement=q.dueling_placement)
        if a.network == "quantum":
            return HybridQuantumQNetwork(obs_dim, n_actions, a.hidden_sizes, q.n_qubits, q.n_layers, q.ansatz, q.diff_method,
                                         embedding_rotation=q.embedding_rotation, reupload=q.reupload,
                                         entangler_pattern=q.entangler_pattern, train_circuit=q.train_circuit, **kw)
        return ClassicalBottleneckQNetwork(obs_dim, n_actions, a.hidden_sizes, q.n_qubits, q.n_layers, **kw)
    if a.network == "rainbow":
        r = a.rainbow
        return RainbowNetwork(obs_dim, n_actions, a.hidden_sizes, r.num_atoms, r.v_min, r.v_max, r.noisy_std, noisy=a.noisy)
    raise ConfigError(f"Unknown network '{a.network}'")
