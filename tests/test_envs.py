import numpy as np
import pytest

from uhqdqn.config import build_config
from uhqdqn.envs import MazeV2Env, env_dims, make_env
from helpers import OBS_ACT, tiny_cfg


@pytest.mark.parametrize("slug,dims", list(OBS_ACT.items()))
def test_four_environments_dims_and_reset_step(slug, dims):
    env = make_env(build_config("dqn", slug).env)
    assert env_dims(env) == dims
    obs, _ = env.reset(seed=0)
    assert obs.shape == (dims[0],) and obs.dtype == np.float32
    obs2, r, term, trunc, info = env.step(env.action_space.sample())
    assert obs2.shape == obs.shape and isinstance(float(r), float)


def test_exactly_four_benchmark_environments_exist():
    from uhqdqn.config import ENV_NAMES, ENV_SLUGS
    assert ENV_NAMES == ("CartPole-v1", "LunarLander-v3", "Maze V2", "MountainCar-v0") and len(ENV_SLUGS) == 4
    import pathlib
    from uhqdqn.config import CONFIG_DIR
    assert sorted(p.stem for p in (CONFIG_DIR / "envs").glob("*.yaml")) == sorted(ENV_SLUGS)


def test_episode_info_and_success_criteria():
    # CartPole: return threshold. 5-step episode has return 5 -> success iff threshold <= 5
    for thr, expect in ((3.0, True), (10.0, False)):
        cfg = build_config("dqn", "cartpole", set_overrides=["env.max_episode_steps=5", f"env.success.return_threshold={thr}"])
        env = make_env(cfg.env)
        env.reset(seed=0)
        for t in range(5):
            _, _, term, trunc, info = env.step(t % 2)
        assert trunc and info["is_success"] is expect and info["episode_return"] == 5.0 and info["episode_length"] == 5
    # MountainCar: truncation at the time limit is NOT success
    env = make_env(build_config("dqn", "mountaincar", set_overrides=["env.max_episode_steps=7"]).env)
    env.reset(seed=0)
    for _ in range(7):
        _, _, term, trunc, info = env.step(1)
    assert trunc and not term and info["is_success"] is False


def test_lunarlander_reports_landing_flag():
    env = make_env(build_config("dqn", "lunarlander", set_overrides=["env.max_episode_steps=300"]).env)
    env.reset(seed=0)
    done = False
    while not done:
        _, r, term, trunc, info = env.step(0)  # do nothing -> crash
        done = term or trunc
    assert info["landed"] is False and info["is_success"] is False and "episode_return" in info


def test_obs_scaling_bounds_and_rejection_for_infinite_bounds():
    env = make_env(build_config("dqn", "mountaincar").env)
    o, _ = env.reset(seed=0)
    assert env.observation_space.low.min() == -1 and np.all(np.abs(o) <= 1.0)
    with pytest.raises(ValueError):
        make_env(build_config("dqn", "cartpole", set_overrides=["env.obs_scaling=bounds"]).env)


# ------------------------------------------------------------------ Maze V2
def _shortest_actions(env):
    from collections import deque
    moves = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}
    q, prev = deque([env.start]), {env.start: None}
    while q:
        cur = q.popleft()
        if cur == env.goal:
            break
        for a, (dr, dc) in moves.items():
            n = (cur[0] + dr, cur[1] + dc)
            if not env._blocked(*n) and n not in prev:
                prev[n] = (cur, a)
                q.append(n)
    acts, cur = [], env.goal
    while prev[cur] is not None:
        cur, a = prev[cur]
        acts.append(a)
    return acts[::-1]


def test_maze_is_solvable_with_known_optimal_return():
    env = MazeV2Env()
    assert env.shortest_path_length() == 24
    acts = _shortest_actions(env)
    env.reset()
    total = 0.0
    for a in acts:
        _, r, term, trunc, info = env.step(a)
        total += r
    assert term and not trunc and info["reached_goal"] and len(acts) == 24
    assert total == pytest.approx(24 * -0.01 + 1.0)


def test_maze_observation_bumps_and_truncation():
    env = MazeV2Env(max_episode_steps=5)
    obs, _ = env.reset()
    assert obs.shape == (8,) and obs.dtype == np.float32 and env.observation_space.contains(obs)
    assert obs[4:].tolist() == [1.0, 0.0, 1.0, 0.0]  # at (0,0): up & left blocked (border), down & right free
    o, r, term, trunc, info = env.step(0)  # bump into the border
    assert info["bumped"] and env.pos == (0, 0) and r == pytest.approx(-0.01 - 0.02) and not term
    env.step(1)
    assert env.pos == (1, 0)
    env.step(3)  # (1,1) is a wall
    assert env.pos == (1, 0)
    _, _, term, trunc, _ = env.step(2)  # 4th step (bump into the left border)
    assert not trunc and not term
    _, _, term, trunc, _ = env.step(2)  # 5th step reaches max_episode_steps=5
    assert trunc and not term
    with pytest.raises(ValueError):
        env.step(7)


def test_maze_is_deterministic():
    a, b = MazeV2Env(), MazeV2Env()
    a.reset(seed=1), b.reset(seed=2)
    for act in [3, 3, 1, 1, 0, 2, 3, 3]:
        oa, ra, *_ = a.step(act)
        ob, rb, *_ = b.step(act)
        assert np.array_equal(oa, ob) and ra == rb
