# Demo API reference

Served by `python scripts/demo.py` (default `http://127.0.0.1:8000`), localhost only. The source of truth for payload shapes is the dashboard's
`dashboard/docs/API_CONTRACT.md` and `dashboard/src/api/types.ts`; `tests/test_demo_backend.py` parses `types.ts` and checks real responses against it.
Errors are JSON `{"error": "..."}` with HTTP 400 (invalid request / `DemoError`) or 500. Every list response has `source` (`live` | `recorded`) and `items`.

## GET
| Route | Notes |
|---|---|
| `/api/health` | status, versions, CPU/GPU, `renderingAvailable`, `quantumAvailable`, `activeTrainingRunId` |
| `/api/algorithms` | **exactly 4** active algorithms (planned variants are never served) |
| `/api/environments` | the 4 environments with action names and observation labels |
| `/api/models?environment=&algorithm=` | registry with provenance badge: PRETRAINED / SAVED EXPERIMENT / LIVE TRAINING / UNTRAINED |
| `/api/models/active` | the currently loaded model |
| `/api/checkpoints?model_id=` | checkpoints of a model |
| `/api/experiments?category=` , `/api/experiments/{id}/metrics` | recorded runs and their curves |
| `/api/training/config-schema?algorithm=&environment=` | editable fields with real resolved defaults |
| `/api/training/{run}/status` , `/api/training/{run}/stream` | status; SSE progress stream |
| `/api/watch/{session}/state` , `/api/watch/{session}/stream` | session state; SSE per-step events (observation, action, Q-values, frame) |
| `/api/recordings` | recorded MP4/GIF files (served under `/videos/<name>`) |
| `/api/compare?environment=&run_ids=a,b` | recorded-run comparison |
| `/api/inspect/circuit?model_id=` | circuit description (HQDQN models only) |

## POST
| Route | Notes |
|---|---|
| `/api/models/{id}/load` | load a model |
| `/api/training/start` | body: algorithm, environment, config. Planned algorithms and reserved seeds 0-4 are rejected. One live run at a time |
| `/api/training/{run}/{pause\|resume\|stop}` | pause = graceful stop with checkpoint; resume = new process with `--resume` |
| `/api/watch/session` | create a live session on the real environment |
| `/api/watch/{session}/<control>` | `play`, `pause`, `step`, `reset`, `stop`, `record/start`, `record/stop` (verified in `contract.py::watch_control`) |
| `/api/inspect/forward` | forward pass through the circuit (exact and shot-based) |

Static: the built dashboard (`dashboard/dist`) is served from `/`; without it a plain page explains how to build it.

## Experiment monitor (read-only; see docs/LIVE_MONITOR.md)
| Route | Notes |
|---|---|
| `GET /api/monitor/runs` | every run directory found under `outputs/` (and `UHQDQN_MONITOR_OUTPUTS`): derived status, progress, latest metrics. Filters `kind`, `name`, `status` |
| `GET /api/monitor/runs/{id}` | detail: config digest, manifest digest, series (periodic eval, training log, episodes; thinned to <= 700 points), final evaluation (`last` / `best`), checkpoint files, integrity check |
| `GET /api/monitor/plans` | experiment specs in `configs/experiments` (kind pilot/formal) with run counts |
| `GET /api/monitor/matrix?plan=` | the planned runs of a spec (formal: 80) merged with what exists: status per run (`queued` if not started), counts, grouping by algorithm / environment / seed, unexpected runs, config-vs-plan check, remaining-time estimate |
| `GET /api/monitor/results?kind=&name=` | final results of verified completed runs (last checkpoint) per run and aggregated, plus excluded runs with reasons |
| `GET /api/monitor/curves?kind=&name=&env=` | periodic evaluation curves per run and across-seed mean/std |
| `GET /api/monitor/stream` | Server-Sent Events, see LIVE_MONITOR.md |
Unknown ids/plans return HTTP 400 `{"error": ...}`. Missing values are `null`, never 0.

## Quantum Inspector endpoints (environment-aware)
| Route | Notes |
|---|---|
| `GET /api/inspect/observation?model_id=&seed=` | the model's environment as it really is: dimension, labelled features (name, unit, kind, ranges), scaling (`applied`, kind), `matchesModel`, actions, Maze V2 layout (`maze`: rows, cols, walls, start, goal) and a **real sample** observation (`sample.networkInput`, `sample.raw`, derived maze cells) |
| `POST /api/inspect/forward` | body `{modelId, observation | rawObservation, shots?}`. `observation` = the vector the network receives; `rawObservation` = the environment's own values (physical units where scaled; identical for unscaled environments). Send one. A wrong length returns HTTP 400 with `Observation must be N finite numbers for <env> (<feature names>); received M.` |
The forward response adds `stages.raw` (`values` = raw environment observation, `labels`, `units`, `kinds`, `networkInput`, `scaling`, `derived`) and `architecture` (`rawDim`, `networkInputDim`, `encoderHidden`, `encoderOutDim`, `nQubits`, `nMeasurements`, `decoderHidden`, `nActions`, `actionLabels`) taken from the loaded model.
