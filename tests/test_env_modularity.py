import gymnasium as gym
import numpy as np
import pytest

from uhqdqn.config import ENV_NAMES, ENV_SLUGS, ConfigError, build_config
from uhqdqn.envs import MazeEnv, MazeSpec, load_layout, make_env, register_env, render_frame, unregister_env
from helpers import OBS_ACT


@pytest.mark.parametrize("slug", list(OBS_ACT))
def test_rgb_frames_come_from_the_real_environment_and_change_with_actions(slug):
    env = make_env(build_config("dqn", slug).env, render_mode="rgb_array")
    env.reset(seed=3)
    f0 = render_frame(env)
    assert f0.ndim == 3 and f0.shape[2] == 3 and f0.dtype == np.uint8
    for _ in range(40):
        env.step({"maze_v2": 3, "mountaincar": 2}.get(slug, env.action_space.sample()))
    f1 = render_frame(env)
    assert f1.shape == f0.shape and not np.array_equal(f0, f1)


def test_frames_depend_on_the_actions_taken():
    cfg = build_config("dqn", "maze_v2").env
    frames = {}
    for a in (1, 3):
        env = make_env(cfg, render_mode="rgb_array")
        env.reset(seed=0)
        env.step(a)
        frames[a] = render_frame(env)
    assert not np.array_equal(frames[1], frames[3])


def test_render_requires_rgb_mode():
    env = make_env(build_config("dqn", "cartpole").env)
    env.reset(seed=0)
    with pytest.raises(RuntimeError):
        render_frame(env)


def test_formal_benchmark_is_pinned_to_exactly_four_environments():
    assert ENV_NAMES == ("CartPole-v1", "LunarLander-v3", "Maze V2", "MountainCar-v0") and len(ENV_SLUGS) == 4
    for slug, name in (("cartpole", "CartPole-v1"), ("my_cartpole", "CartPole-v1")):
        with pytest.raises(ValueError):
            register_env(slug, name, lambda c, r: gym.make("CartPole-v1"))


def test_registering_an_extra_environment_works_end_to_end_without_changing_the_formal_list(tmp_path):
    import shutil
    from uhqdqn.agents import build_agent
    from uhqdqn.config import CONFIG_DIR, all_env_slugs
    from uhqdqn.envs import env_dims
    cdir = tmp_path / "configs"
    shutil.copytree(CONFIG_DIR, cdir)
    (cdir / "envs" / "toy.yaml").write_text(
        "env: {name: Toy-v0, success: {criterion: return_threshold, return_threshold: 10.0}}\n"
        "train: {total_steps: 100, eval_interval: 50, checkpoint_interval: 50, log_interval: 50}\n"
        "agent: {learning_starts: 32, batch_size: 16, buffer_capacity: 200, hidden_sizes: [8]}\n"
        "per_algo: {rainbow: {agent: {rainbow: {v_min: 0.0, v_max: 20.0}}}}\n")
    register_env("toy", "Toy-v0", lambda cfg, rm: gym.make("CartPole-v1", render_mode=rm))
    try:
        cfg = build_config("hqdqn", "toy", config_dir=cdir)
        env = make_env(cfg.env)
        assert cfg.env.name == "Toy-v0" and "toy" in all_env_slugs()
        agent = build_agent(cfg, *env_dims(env))
        obs, _ = env.reset(seed=0)
        assert 0 <= agent.greedy_action(obs) < 2 and len(ENV_SLUGS) == 4
        with pytest.raises(ValueError):
            register_env("toy", "Toy-v0", lambda c, r: None)
    finally:
        unregister_env("Toy-v0")
    assert "toy" not in all_env_slugs()
    with pytest.raises(ConfigError):
        build_config("hqdqn", "toy", config_dir=cdir)


def test_beacon_reach_is_reported_as_unimplemented_not_silently_missing():
    with pytest.raises(ConfigError, match="NOT implemented"):
        build_config("dqn", "beacon_reach")


def test_maze_layout_can_be_replaced_by_an_external_specification(tmp_path):
    f = tmp_path / "tiny_maze.txt"
    f.write_text("S.#\n.##\n..G\n")
    assert load_layout(f) == ("S.#", ".##", "..G")
    env = make_env(build_config("dqn", "maze_v2", set_overrides=[f"env.maze.layout_file={f.as_posix()}"]).env)
    env.reset()
    for a in (1, 1, 3, 3):
        _, r, term, trunc, info = env.step(a)
    assert term and info["is_success"] and env.unwrapped.shortest_path_length() == 4 and env.unwrapped.h == 3


@pytest.mark.parametrize("bad", ["S.\n..\n", "S.G\nS.G\n", "S#G\nx..\n", "S\n"])
def test_invalid_maze_layouts_are_rejected(bad, tmp_path):
    f = tmp_path / "bad.txt"
    f.write_text(bad)
    with pytest.raises(ValueError):
        MazeSpec(load_layout(f))


def test_default_maze_v2_is_unchanged_by_modularisation():
    inner = make_env(build_config("dqn", "maze_v2").env).unwrapped
    assert (inner.h, inner.w, inner.start, inner.goal, inner.shortest_path_length()) == (8, 8, (0, 0), (7, 7), 24) and isinstance(inner, MazeEnv)
