"""Seed management and RNG state capture/restoration."""
from __future__ import annotations

import contextlib
import random
import zlib
from typing import Any, Dict, Iterator

import numpy as np
import torch


def derive_seed(base: int, stream: str, index: int = 0) -> int:
    """Deterministically derive an independent 32-bit seed for a named stream.

    The same (base, stream, index) always yields the same seed on every platform, and different
    streams (e.g. 'train_env', 'eval_env', 'final_eval') never collide in practice.
    """
    ss = np.random.SeedSequence([int(base), zlib.crc32(stream.encode("utf-8")), int(index)])
    return int(ss.generate_state(1, dtype=np.uint32)[0])


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_rng_state() -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: Dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu() if hasattr(state["torch"], "cpu") else state["torch"])
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])


@contextlib.contextmanager
def preserve_rng_state() -> Iterator[None]:
    """Restore all global RNG streams on exit (used so evaluation cannot perturb training)."""
    state = get_rng_state()
    try:
        yield
    finally:
        set_rng_state(state)
