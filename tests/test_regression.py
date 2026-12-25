"""Pinned numeric regression checks for shared components (hand-computed or frozen reference values)."""
import numpy as np
import pytest
import torch

from uhqdqn.models import project_distribution
from uhqdqn.replay import PrioritizedReplayBuffer
from uhqdqn.seeding import derive_seed
from uhqdqn.envs import MazeV2Env
from uhqdqn.agents import double_dqn_target, dqn_target


# Snapshot of this implementation (SeedSequence + crc32 stream ids) taken when the project was written.
FROZEN_SEEDS = [234875633, 1991002567, 3287676466]


def test_derive_seed_frozen_values():
    # If these change, previously produced results can no longer be reproduced.
    assert [derive_seed(0, "train_env", 0), derive_seed(0, "final_eval", 3), derive_seed(1000, "agent_rng")] == FROZEN_SEEDS


def test_hand_computed_double_dqn_example():
    r, d, t = torch.tensor([1.0]), torch.tensor([0.99]), torch.tensor([0.0])
    y = double_dqn_target(r, d, t, torch.tensor([[0.0, 2.0, 1.0]]), torch.tensor([[10.0, 3.0, 7.0]]))
    assert y.item() == pytest.approx(1 + 0.99 * 3.0)
    assert dqn_target(r, d, t, torch.tensor([[10.0, 3.0, 7.0]])).item() == pytest.approx(1 + 0.99 * 10.0)


def test_hand_computed_projection():
    z = torch.linspace(0, 4, 5)
    p = torch.tensor([[0.5, 0.0, 0.0, 0.0, 0.5]])  # half mass at 0, half at 4
    m = project_distribution(p, torch.tensor([1.0]), torch.tensor([0.5]), z)  # Tz = 1.0 and 3.0
    assert torch.allclose(m, torch.tensor([[0.0, 0.5, 0.0, 0.5, 0.0]]))


def test_per_sampling_is_reproducible_for_fixed_rng():
    b = PrioritizedReplayBuffer(16, 2, alpha=1.0, eps=0.0)
    for i in range(16):
        b.add(np.zeros(2, np.float32), 0, 0.0, np.zeros(2, np.float32), 0.0, 0.99)
    b.update_priorities(np.arange(16), np.arange(1, 17, dtype=float))
    idx1 = b.sample(8, np.random.default_rng(42), 0.4).indices.tolist()
    idx2 = b.sample(8, np.random.default_rng(42), 0.4).indices.tolist()
    assert idx1 == idx2 and idx1 == sorted(idx1)  # stratified sampling => indices ascend segment by segment


def test_maze_layout_constants():
    e = MazeV2Env()
    assert (e.h, e.w, e.start, e.goal) == (8, 8, (0, 0), (7, 7)) and int(e.walls.sum()) == 26 and e.shortest_path_length() == 24
