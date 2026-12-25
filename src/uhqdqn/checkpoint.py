"""Checkpoint manager.

Two kinds of file (clearly distinct purposes):
* FULL checkpoint (``last.pt``)  - everything required to *resume training*: online/target nets, optimizer, counters,
  agent RNG, global RNG streams, trainer state, and (optionally) the replay buffer. Used by ``--resume``.
* MODEL checkpoint (``best.pt``) - online-network weights + config only. Used to *evaluate* (never to resume).

Files are loaded with ``weights_only=False`` because they hold NumPy RNG state; only load checkpoints you created.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import torch

from .config import Config, config_hash, config_to_dict
from .io_utils import atomic_write

FORMAT_VERSION = 1


class CheckpointError(RuntimeError):
    pass


def save_checkpoint(path: Path, payload: Dict[str, Any]) -> None:
    atomic_write(Path(path), lambda f: torch.save(payload, f), mode="wb")


def load_checkpoint(path: Path) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise CheckpointError(f"checkpoint not found: {p}")
    payload = torch.load(p, map_location="cpu", weights_only=False)
    if payload.get("format_version") != FORMAT_VERSION:
        raise CheckpointError(f"unsupported checkpoint format {payload.get('format_version')}")
    return payload


def full_payload(cfg: Config, agent, trainer_state: Dict[str, Any], rng_state: Dict[str, Any], include_replay: bool) -> Dict[str, Any]:
    return {
        "format_version": FORMAT_VERSION, "kind": "full", "algo": cfg.agent.algo, "env": cfg.env.name,
        "config": config_to_dict(cfg), "config_hash": config_hash(cfg),
        "agent": agent.state_dict(include_replay=include_replay), "trainer": trainer_state, "rng": rng_state,
    }


def model_payload(cfg: Config, agent, extra: Dict[str, Any] | None = None) -> Dict[str, Any]:
    return {
        "format_version": FORMAT_VERSION, "kind": "model", "algo": cfg.agent.algo, "env": cfg.env.name,
        "config": config_to_dict(cfg), "config_hash": config_hash(cfg),
        "model": agent.model_state_dict(), "meta": extra or {},
    }
