# Proposed API contract

Proposal for the existing Python project to implement/adapt. Types: `src/api/types.ts` (source of truth). JSON, camelCase. **Every response and stream message includes `"source": "live" | "recorded" | "placeholder" | "synthetic"`** (`live` = computed now by backend; `recorded` = read from saved files/logs). List endpoints return `{ "source": ..., "items": [...] }`. Errors: non-2xx. CORS must allow the dashboard origin.

## System
| Method | Path | Response |
|---|---|---|
| GET | /api/health | `{source,status:"ok",version,cpu,gpu,renderingAvailable,quantumAvailable,activeTrainingRunId}` |
| GET | /api/algorithms | `{items:[{id:"dqn"\|"double_dqn"\|"hqdqn"\|"rainbow",name,description}]}` |
| GET | /api/environments | `{items:[{id,name,actions:[str],observationLabels:[str],framesAvailable}]}` |

## Models
| GET | /api/models | `{items:[ModelRecord]}` (id,name,algorithm,environment,steps,episodes,seed,createdAt,evalMean,evalStd,evalEpisodes,sizeBytes,path,status:"available"\|"missing"\|"incompatible",experimentCategory,config,stats) |
|---|---|---|
| GET | /api/models/{id} | ModelRecord |
| GET | /api/models/active | `{source,modelId\|null}` |
| POST | /api/models/{id}/load | `{source,modelId}` |
| GET | /api/checkpoints?model_id= | `{items:[{id,modelId,step,path,sizeBytes,status}]}` |

## Experiments
| GET | /api/experiments?category=pilot\|ablation\|benchmark | `{items:[ExperimentRecord]}` |
|---|---|---|
| GET | /api/experiments/{id} | ExperimentRecord |
| GET | /api/experiments/{id}/metrics | `{items:[CompareRun]}` |

`CompareRun`: `{source,runId,modelId,algorithm,environment,seed,experimentId,curve:[{step,reward}],evalRewards:[..],evalEpisodes,finalEval,best,trainTimeSec,stats}`.

## Training
| POST | /api/training/start | body `{algorithm,environment,config:{...},resumeFromModelId?}` → `{source,runId}` |
|---|---|---|
| POST | /api/training/{run_id}/pause \| resume \| stop | `{source}` |
| GET | /api/training/{run_id}/status | TrainingEvent |
| STREAM | /api/training/{run_id}/stream | SSE, each `data:` is a TrainingEvent JSON |
| GET | /api/training/config-schema?algorithm= | `{source,algorithm,fields:[{key,label,type:"number"\|"integer"\|"boolean"\|"select"\|"string",default,min,max,step,options,group,help}]}` |

Config form is generated from this schema; expose only settings the algorithm really supports (Rainbow components, HQDQN quantum fields). Keys used by the UI are free-form; the dashboard sends them back verbatim in `config`.
`TrainingEvent`: `{source,runId,status:"starting"\|"running"\|"paused"\|"stopped"\|"completed"\|"failed",step,totalSteps,episode,episodeReward,movingAvg,loss,epsilon,meanQ,tdError,gradNorm,stepsPerSec,bufferFill(0-1),evalReward,elapsedSec,etaSec,log:[str]}` — all but source/runId/status/step optional.

## Watch
| POST | /api/watch/session | `{algorithm,environment,modelId?,seed,greedy}` → `{source,sessionId}` |
|---|---|---|
| POST | /api/watch/{id}/play | body `{speed}` |
| POST | /api/watch/{id}/pause \| step \| reset \| record/start \| record/stop | `{source}` |
| STREAM | /api/watch/{id}/stream | SSE of WatchStep |
| GET | /api/watch/{id}/state | latest WatchStep (polling fallback — added to the proposal) |
| GET | /api/recordings | `{items:[{id,sessionId,createdAt,path,environment,algorithm}]}` |

`WatchStep`: `{source,sessionId,episode,step,observation:[..],action,actionName,qValues:[..],reward,cumulativeReward,terminated,truncated,terminationReason,frame(base64 jpeg/png or data URL),episodeLength}`.

## Comparison
GET `/api/compare?environment=...&run_ids=a,b,c` → `{items:[CompareRun]}` (`run_ids` optional = all runs for the environment).

## Quantum inspection
- GET `/api/inspect/circuit?model_id=` → `{source,modelId,nQubits,layers:[{name,gates:[{name,targets:[int],controls?:[int],param?:str,value?:num}]}],measuredQubits,measurement,parameters:[{name,value,trainable}],execution}`. Must describe the real circuit. `execution` must be honest (e.g. "classical state-vector simulation").
- POST `/api/inspect/forward` body `{modelId,observation:[..],shots?}` → `{source,modelId,execution,stages:{raw:{values},preprocessed?,encoded?,measurement:{expectations?,probabilities?,basisLabels?,shots,exact,note?},decoded?,qValues:{values,selectedAction}},baselineQValues?:{values}}`. `baselineQValues` only from a real classical counterpart.

## Streaming behaviour
Frontend uses `EventSource` (SSE) with auto-reconnect; after 3 consecutive errors it falls back to polling the status/state endpoints every 1.5 s. (WebSocket can be added in `src/api/http.ts`.)

## Addendum: experiment monitor endpoints (additive; independent of the `Api` interface and of the mock adapter)
The Live Monitor and Benchmark pages use `src/api/monitor.ts` and the read-only `GET /api/monitor/*` routes documented in `docs/API_REFERENCE.md` and `docs/LIVE_MONITOR.md`.
They have no mock implementation by design: these pages must never show synthetic data. Missing values are `null`.

## Addendum: Quantum Inspector observation description
`GET /api/inspect/observation` and the optional `rawObservation` field of `POST /api/inspect/forward` are additive. Their TypeScript shapes (`ObservationInfo`, `RawStage`, `ForwardArchitecture`) are declared in `src/api/types.ts`; all new fields are optional on existing types, so the mock adapter is unaffected.
