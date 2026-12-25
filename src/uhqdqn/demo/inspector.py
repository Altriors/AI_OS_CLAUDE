"""Environment tables for the dashboard (action names, observation features) and real-observation sampling.

ONE table (``ENV_FEATURES``) defines the names, units and kinds of every environment's observation vector; slider ranges, labels in
``/api/environments`` and the Quantum Inspector are all derived from it, so a label can never describe the wrong environment.
``observation_info`` combines that table with facts read from the LIVE environment (observation dimension, scaling wrapper, raw bounds,
maze layout) and refuses to label features it cannot verify (``labelsVerified`` False -> generic "Feature i" names)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from ..envs import make_env
from ..seeding import derive_seed

# name, unit, kind, slider range of the vector the NETWORK receives, description.  Order = index in the observation vector.
_F = lambda name, unit, kind, lo, hi, desc: {"name": name, "unit": unit, "kind": kind, "lo": lo, "hi": hi, "description": desc}  # noqa: E731
ENV_FEATURES: Dict[str, List[Dict[str, Any]]] = {
    "cartpole": [
        _F("Cart position", "m", "continuous", -2.4, 2.4, "Cart position on the track (episode fails beyond +/-2.4)"),
        _F("Cart velocity", "m/s", "continuous", -3.0, 3.0, "Cart velocity"),
        _F("Pole angle", "rad", "continuous", -0.42, 0.42, "Pole angle from vertical (episode fails beyond about +/-0.21 rad = 12 degrees)"),
        _F("Pole angular velocity", "rad/s", "continuous", -3.5, 3.5, "Pole angular velocity"),
    ],
    "lunarlander": [
        _F("Horizontal position", "normalised", "continuous", -1.5, 1.5, "Horizontal position relative to the landing pad (0 = pad centre), normalised by the environment"),
        _F("Vertical position", "normalised", "continuous", 0.0, 1.5, "Height above the landing pad, normalised by the environment"),
        _F("Horizontal velocity", "scaled", "continuous", -5.0, 5.0, "Horizontal velocity (environment-scaled)"),
        _F("Vertical velocity", "scaled", "continuous", -5.0, 5.0, "Vertical velocity (environment-scaled)"),
        _F("Angle", "rad", "continuous", -3.14, 3.14, "Lander angle"),
        _F("Angular velocity", "scaled", "continuous", -5.0, 5.0, "Angular velocity (environment-scaled)"),
        _F("Left leg contact", "0/1", "binary", 0.0, 1.0, "1 while the left leg touches the ground"),
        _F("Right leg contact", "0/1", "binary", 0.0, 1.0, "1 while the right leg touches the ground"),
    ],
    # Maze V2 (this project's own environment; src/uhqdqn/envs/maze.py::_obs). It has NO heading/direction: the agent moves directly in 4 directions.
    "maze_v2": [
        _F("Agent row (normalised)", "row/(H-1)", "continuous", 0.0, 1.0, "Agent row divided by (grid height - 1)"),
        _F("Agent column (normalised)", "col/(W-1)", "continuous", 0.0, 1.0, "Agent column divided by (grid width - 1)"),
        _F("Goal row offset", "(goal-agent)/(H-1)", "continuous", -1.0, 1.0, "Goal row minus agent row, divided by (grid height - 1)"),
        _F("Goal column offset", "(goal-agent)/(W-1)", "continuous", -1.0, 1.0, "Goal column minus agent column, divided by (grid width - 1)"),
        _F("Blocked up", "0/1", "binary", 0.0, 1.0, "1 if the cell above is a wall or outside the grid"),
        _F("Blocked down", "0/1", "binary", 0.0, 1.0, "1 if the cell below is a wall or outside the grid"),
        _F("Blocked left", "0/1", "binary", 0.0, 1.0, "1 if the cell to the left is a wall or outside the grid"),
        _F("Blocked right", "0/1", "binary", 0.0, 1.0, "1 if the cell to the right is a wall or outside the grid"),
    ],
    # MountainCar: the environment's own observation is (position, velocity) in physical units; this project scales it to [-1, 1] with the space bounds.
    "mountaincar": [
        _F("Car position", "m", "continuous", -1.0, 1.0, "Car position along the hill (physical range -1.2 .. 0.6; the flag is at 0.5)"),
        _F("Car velocity", "m/step", "continuous", -1.0, 1.0, "Car velocity (physical range -0.07 .. 0.07)"),
    ],
}
REPRESENTATION: Dict[str, str] = {
    "cartpole": "Gymnasium CartPole-v1 observation (4 values), passed to the network unscaled.",
    "lunarlander": "Gymnasium LunarLander-v3 observation (8 values), passed to the network unscaled.",
    "maze_v2": "Maze V2's own state vector (8 values: normalised agent position, goal offset, 4 blocked-neighbour flags). There is no heading/direction.",
    "mountaincar": "Gymnasium MountainCar-v0 observation (position, velocity). The network receives it scaled to [-1, 1] using the observation-space bounds.",
}
ENV_TITLES: Dict[str, str] = {"cartpole": "CartPole-v1", "lunarlander": "LunarLander-v3", "maze_v2": "Maze V2", "mountaincar": "MountainCar-v0"}

# Slider ranges for the vector the NETWORK receives (after any observation scaling), per environment.
OBS_SPEC: Dict[str, List[tuple]] = {slug: [(f["name"], f["lo"], f["hi"]) for f in feats] for slug, feats in ENV_FEATURES.items()}
ACTION_NAMES: Dict[str, List[str]] = {
    "cartpole": ["push left", "push right"], "lunarlander": ["no-op", "fire left engine", "fire main engine", "fire right engine"],
    "maze_v2": ["up", "down", "left", "right"], "mountaincar": ["push left", "no push", "push right"],
}


def obs_labels(env_slug: str) -> List[str]:
    return [f["name"] for f in ENV_FEATURES[env_slug]]


def obs_spec(env_slug: str) -> List[Dict[str, Any]]:
    return [{"name": n, "min": lo, "max": hi, "default": (lo + hi) / 2 if env_slug != "maze_v2" else 0.0} for n, lo, hi in OBS_SPEC[env_slug]]


def sample_real_observation(cfg, seed: int = 0, steps: int = 0) -> List[float]:
    """An observation produced by the REAL environment (optionally after ``steps`` random actions). It is the vector the NETWORK receives."""
    env = make_env(cfg.env)
    obs, _ = env.reset(seed=derive_seed(seed, "inspector_obs"))
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        obs, _, term, trunc, _ = env.step(int(rng.integers(env.action_space.n)))
        if term or trunc:
            obs, _ = env.reset(seed=derive_seed(seed, "inspector_obs", 1))
    env.close()
    return [float(x) for x in obs]


# ----------------------------------------------------------------------------------------------- observation description (read from the live env)
def _finite(a) -> Optional[List[float]]:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    return [float(x) for x in a] if np.all(np.isfinite(a)) else None


def observation_info(cfg, env_slug: str) -> Dict[str, Any]:
    """What the model's environment really observes: dimension, features, scaling, raw bounds and (for the maze) the actual layout."""
    env = make_env(cfg.env)
    try:
        dim = int(env.observation_space.shape[0])
        raw_space = env.unwrapped.observation_space
        scaling = cfg.env.obs_scaling
        table = ENV_FEATURES.get(env_slug)
        verified = bool(table) and len(table) == dim
        feats = []
        raw_lo, raw_hi = _finite(raw_space.low), _finite(raw_space.high)
        for i in range(dim):
            f = dict(table[i]) if verified else {"name": f"Feature {i}", "unit": "", "kind": "continuous", "lo": -1.0, "hi": 1.0,
                                                 "description": "unlabelled (the feature table does not match this environment)"}
            f["index"] = i
            f["networkLo"], f["networkHi"] = f.pop("lo"), f.pop("hi")
            f["rawLo"] = raw_lo[i] if (scaling == "bounds" and raw_lo) else None
            f["rawHi"] = raw_hi[i] if (scaling == "bounds" and raw_hi) else None
            feats.append(f)
        info: Dict[str, Any] = {
            "envSlug": env_slug, "envName": ENV_TITLES.get(env_slug, env_slug), "dimension": dim, "labelsVerified": verified,
            "representation": REPRESENTATION.get(env_slug, ""), "features": feats, "actions": ACTION_NAMES.get(env_slug, []),
            "scaling": {"applied": scaling == "bounds", "kind": scaling,
                        "note": ("The environment's observation is mapped to [-1, 1] with the observation-space bounds before the network sees it; the physical values are shown as 'raw'."
                                 if scaling == "bounds" else "No scaling: the network receives the environment's observation unchanged (raw = network input).")},
        }
        if env_slug == "maze_v2":
            u = env.unwrapped
            info["maze"] = {"rows": int(u.h), "cols": int(u.w), "walls": [[int(r), int(c)] for r, c in zip(*np.nonzero(u.walls))],
                            "start": list(map(int, u.start)), "goal": list(map(int, u.goal))}
        return info
    finally:
        env.close()


def network_to_raw(info: Dict[str, Any], x: List[float]) -> List[float]:
    """Network input -> the environment's raw observation (inverse of the bounds scaling; identity when no scaling is applied)."""
    if not info["scaling"]["applied"]:
        return [float(v) for v in x]
    return [float(f["rawLo"] + (v + 1.0) / 2.0 * (f["rawHi"] - f["rawLo"])) for f, v in zip(info["features"], x)]


def raw_to_network(info: Dict[str, Any], raw: List[float]) -> List[float]:
    if not info["scaling"]["applied"]:
        return [float(v) for v in raw]
    return [float(2.0 * (v - f["rawLo"]) / (f["rawHi"] - f["rawLo"]) - 1.0) for f, v in zip(info["features"], raw)]


def maze_state(info: Dict[str, Any], network_obs: List[float]) -> Optional[Dict[str, Any]]:
    """Agent and goal cells reconstructed EXACTLY from the Maze V2 vector (row = obs0*(H-1), col = obs1*(W-1), goal = agent + offset*(size-1))."""
    m = info.get("maze")
    if not m:
        return None
    r, c = round(network_obs[0] * (m["rows"] - 1)), round(network_obs[1] * (m["cols"] - 1))
    gr, gc = round(r + network_obs[2] * (m["rows"] - 1)), round(c + network_obs[3] * (m["cols"] - 1))
    return {"agentCell": [int(r), int(c)], "goalCell": [int(gr), int(gc)], "note": "Reconstructed from the observation vector; not an additional input."}
