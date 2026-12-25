# Extending environments

The four formal environments (`cartpole`, `lunarlander`, `maze_v2`, `mountaincar`) are pinned in `config.ENV_SLUGS` and a test enforces this; they cannot be
replaced. Additional environments can be registered for experiments or demos without touching agents or the trainer (source: `src/uhqdqn/envs/registry.py`).
Only 1-D Box observations and Discrete actions are supported.

## A. Replace the Maze V2 layout (e.g. with your supervisor's maze)
Maze V2 in this repository is **this project's own 8x8 design**; the original specification was not supplied.
1. Write a layout file, one row per line, rectangular, characters `#` wall, `.` free, `S` start (exactly one), `G` goal (exactly one), at least 2x2 (validated by `MazeSpec`).
2. Point the config at it: `--set env.maze.layout_file=path/to/layout.txt` (the factory calls `load_layout`), or add `layout_file:` under `env.maze` in `configs/envs/maze_v2.yaml`.
3. Reward constants (`step_penalty`, `bump_penalty`, `goal_reward`) and `max_episode_steps` live in the same YAML block.
Note: changing the layout changes the config hash, so earlier Maze V2 runs will not resume or verify against it, and demo checkpoints trained on the old layout are not comparable.
If the observation size or action count changes, `envs/maze.py` must change accordingly (currently 8-D observation, 4 actions).

## B. Register an additional (non-formal) environment
1. Write a factory `make(cfg: EnvCfg, render_mode) -> gymnasium.Env`.
2. Call `register_env(slug, name, factory)` (raises if the name or slug collides with a formal environment).
3. Add `configs/envs/<slug>.yaml` with `env`, `train` and agent defaults, modelled on `configs/envs/maze_v2.yaml`.
4. For the demo UI, action names and observation labels for a new environment must also be added to the demo inspector tables; the dashboard registry (`dashboard/src/config/registry.ts`) lists environments explicitly.
Additional environments are never part of the primary 16-combination comparison or the formal benchmark.

## C. "Beacon Reach"
Not implemented: its specification was not supplied. Requesting it gives a clear error rather than a guessed environment.
