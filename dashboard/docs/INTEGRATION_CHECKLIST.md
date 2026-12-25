# Integration checklist (what the Python project must expose)

Tick each when verified against the real backend (see API_CONTRACT.md for shapes).

- [ ] **CORS / serving** — allow origin of the dashboard, or mount `dist/` as static files.
- [ ] **Home** — `/api/health` (status, cpu, gpu, `renderingAvailable`, `quantumAvailable`), `/api/models`, `/api/experiments`.
- [ ] **Watch** — `/api/watch/session` creating env+agent (load checkpoint, seeded, greedy flag); play/pause/step/reset; SSE stream of `WatchStep` incl. `observation`, `action`, `qValues`, rewards, `terminated/truncated`; `frame` from `env.render("rgb_array")` encoded JPEG/PNG (needs headless rendering on Windows, e.g. pygame/box2d installed); `/state` for polling; recording start/stop. Q-values for DQN/DDQN/HQDQN direct; for Rainbow (distributional) return expected Q per action.
- [ ] **Training** — `/api/training/config-schema` per algorithm (only real parameters); start/pause/resume/stop in a background thread/process; SSE `TrainingEvent`; optional resume from model/checkpoint.
- [ ] **Compare** — `/api/compare` returning per-seed `curve` (step, reward), `evalRewards`, `evalEpisodes`, `finalEval`, `trainTimeSec`, optional `stats` (params, size, latency, memory) from saved logs.
- [ ] **Quantum Inspector** — `/api/inspect/circuit` (real gates/qubits/params from the HQDQN module) and `/api/inspect/forward` (hook intermediate tensors: raw, preprocessed, encoded, measurement, decoded, Q-values). Report exact vs shots and the true execution mode.
- [ ] **Models** — `/api/models`, `/api/models/active`, `/api/models/{id}/load`, `/api/checkpoints`; `status` computed by checking file existence/loadability.
- [ ] **Experiments** — `/api/experiments?category=` from experiment log folders; `/api/experiments/{id}/metrics`. Classify pilot / ablation / benchmark honestly; set `changedFactor` for ablations.
- [ ] **Provenance** — every payload has `source`; use `recorded` for files, `live` for computed-now.
- [ ] **Maze V2 labels** — fill `actions`/`obs` in `src/config/registry.ts` or return them from `/api/environments`.
- [ ] **Methodology** — replace every `[[FILL IN]]` in `src/content/`.
- [ ] Remove or keep `src/api/mock/` (keep for demos with Demo Data off by default).
