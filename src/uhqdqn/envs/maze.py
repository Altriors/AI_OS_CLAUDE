"""Modular grid-maze environments.

``MazeSpec`` (layout + rewards + step limit) fully describes a maze; ``MazeEnv`` is a generic Gymnasium environment built
from a spec; ``MazeV2Env`` is THIS project's own 8x8 design (the original external Maze specification was not supplied).
A different maze (e.g. the original one, once its specification is available) can be plugged in without touching the
agents: either give ``env.maze.layout_file`` in the config, or register a new environment (see docs/EXTENDING_ENVIRONMENTS.md).

Maze V2 definition (documented design choices):
* Grid 8x8, fixed layout. '#' wall, 'S' start, 'G' goal, '.' free.  Actions Discrete(4): 0=up, 1=down, 2=left, 3=right.
* Deterministic transitions; moving into a wall or outside the grid leaves the agent in place (a "bump").
* Observation Box(float32, (8,)): [row/(H-1), col/(W-1), (goal_row-row)/(H-1), (goal_col-col)/(W-1),
  blocked_up, blocked_down, blocked_left, blocked_right]  (blocked = 1 for wall/border).
* Reward per step: step_penalty (+ bump_penalty if bumped); reaching the goal adds goal_reward.
* terminated = reached goal. truncated = max_episode_steps (default 200). Success = reached the goal.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

MAZE_V2_LAYOUT = (
    "S...#...",
    ".##.#.#.",
    ".#..#.#.",
    ".#.##.#.",
    ".#....#.",
    ".####.#.",
    "......#.",
    ".######G",
)
_MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1))


@dataclass(frozen=True)
class MazeSpec:
    layout: Tuple[str, ...]
    step_penalty: float = -0.01
    bump_penalty: float = -0.02
    goal_reward: float = 1.0
    max_episode_steps: int = 200

    def __post_init__(self):
        rows = self.layout
        if not rows or len({len(r) for r in rows}) != 1:
            raise ValueError("maze layout must be a non-empty rectangle")
        flat = "".join(rows)
        if set(flat) - set("#.SG"):
            raise ValueError("maze layout may only contain '#', '.', 'S', 'G'")
        if flat.count("S") != 1 or flat.count("G") != 1:
            raise ValueError("maze layout needs exactly one 'S' and one 'G'")
        if min(len(rows), len(rows[0])) < 2:
            raise ValueError("maze must be at least 2x2")


def load_layout(path: str | Path) -> Tuple[str, ...]:
    """Read a layout file (one row per line; '#', '.', 'S', 'G')."""
    return tuple(line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip())


class MazeEnv(gym.Env):
    metadata = {"render_modes": ["ansi", "rgb_array"]}
    CELL = 40

    def __init__(self, spec: MazeSpec, max_episode_steps: Optional[int] = None, render_mode: Optional[str] = None):
        super().__init__()
        self.spec = spec
        self.layout = spec.layout
        self.h, self.w = len(self.layout), len(self.layout[0])
        self.walls = np.array([[c == "#" for c in row] for row in self.layout], dtype=bool)
        self.start, self.goal = self._find("S"), self._find("G")
        self.step_penalty, self.bump_penalty, self.goal_reward = spec.step_penalty, spec.bump_penalty, spec.goal_reward
        self.max_episode_steps = spec.max_episode_steps if max_episode_steps is None else int(max_episode_steps)
        self.render_mode = render_mode
        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(8,), dtype=np.float32)
        self.pos = self.start
        self.t = 0

    def _find(self, ch: str) -> Tuple[int, int]:
        for r, row in enumerate(self.layout):
            if ch in row:
                return (r, row.index(ch))
        raise ValueError(ch)  # pragma: no cover

    def _blocked(self, r: int, c: int) -> bool:
        return r < 0 or c < 0 or r >= self.h or c >= self.w or bool(self.walls[r, c])

    def _obs(self) -> np.ndarray:
        r, c = self.pos
        blocked = [float(self._blocked(r + dr, c + dc)) for dr, dc in _MOVES]
        return np.array(
            [r / (self.h - 1), c / (self.w - 1), (self.goal[0] - r) / (self.h - 1), (self.goal[1] - c) / (self.w - 1), *blocked],
            dtype=np.float32,
        )

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        super().reset(seed=seed)
        self.pos, self.t = self.start, 0
        return self._obs(), {"position": self.pos}

    def step(self, action):
        action = int(action)
        if not self.action_space.contains(action):
            raise ValueError(f"invalid action {action}")
        dr, dc = _MOVES[action]
        nr, nc = self.pos[0] + dr, self.pos[1] + dc
        bumped = self._blocked(nr, nc)
        if not bumped:
            self.pos = (nr, nc)
        self.t += 1
        reward = self.step_penalty + (self.bump_penalty if bumped else 0.0)
        terminated = self.pos == self.goal
        if terminated:
            reward += self.goal_reward
        truncated = (not terminated) and self.t >= self.max_episode_steps
        return self._obs(), float(reward), terminated, truncated, {"position": self.pos, "bumped": bumped, "reached_goal": terminated}

    def render(self):
        if self.render_mode == "rgb_array":
            return self._render_rgb()
        rows = [list(r) for r in self.layout]
        rows[self.pos[0]][self.pos[1]] = "A"
        return "\n".join("".join(r) for r in rows)

    def _render_rgb(self) -> np.ndarray:
        n = self.CELL
        img = np.empty((self.h * n, self.w * n, 3), np.uint8)
        for r in range(self.h):
            for c in range(self.w):
                color = (30, 34, 48) if self.walls[r, c] else (236, 240, 245)
                if (r, c) == self.start:
                    color = (196, 214, 255)
                if (r, c) == self.goal:
                    color = (88, 196, 124)
                img[r * n:(r + 1) * n, c * n:(c + 1) * n] = color
                if not self.walls[r, c]:
                    img[r * n, c * n:(c + 1) * n] = (210, 216, 224)
                    img[r * n:(r + 1) * n, c * n] = (210, 216, 224)
        cy, cx = self.pos[0] * n + n // 2, self.pos[1] * n + n // 2
        yy, xx = np.ogrid[:img.shape[0], :img.shape[1]]
        img[(yy - cy) ** 2 + (xx - cx) ** 2 <= (n * 0.34) ** 2] = (28, 100, 230)
        return img

    def shortest_path_length(self) -> int:
        """BFS shortest number of steps from start to goal (used by tests/documentation)."""
        q, seen = deque([(self.start, 0)]), {self.start}
        while q:
            (r, c), d = q.popleft()
            if (r, c) == self.goal:
                return d
            for dr, dc in _MOVES:
                n = (r + dr, c + dc)
                if not self._blocked(*n) and n not in seen:
                    seen.add(n)
                    q.append((n, d + 1))
        return -1


class MazeV2Env(MazeEnv):
    """This project's own 8x8 maze (see module docstring)."""

    def __init__(self, step_penalty=-0.01, bump_penalty=-0.02, goal_reward=1.0, max_episode_steps: Optional[int] = None,
                 render_mode=None, layout: Optional[Tuple[str, ...]] = None):
        spec = MazeSpec(tuple(layout) if layout else MAZE_V2_LAYOUT, float(step_penalty), float(bump_penalty), float(goal_reward))
        super().__init__(spec, max_episode_steps, render_mode)
