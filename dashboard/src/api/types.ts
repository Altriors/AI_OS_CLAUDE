// API payload definitions. Every payload carries `source` (provenance). See docs/API_CONTRACT.md.
export type DataSource = 'live' | 'recorded' | 'placeholder' | 'synthetic';
export interface Sourced { source: DataSource }
export interface ListResponse<T> extends Sourced { items: T[] }
export type AlgoId = 'dqn' | 'double_dqn' | 'hqdqn' | 'rainbow';
export type StreamStatus = 'idle' | 'connecting' | 'open' | 'lost' | 'polling';

export interface Health extends Sourced {
  status: 'ok' | 'degraded';
  version?: string;
  cpu?: string;
  gpu?: string;
  renderingAvailable?: boolean; // backend can send frames
  quantumAvailable?: boolean;   // /api/inspect/* implemented
  activeTrainingRunId?: string | null;
}
export interface AlgorithmInfo extends Sourced { id: AlgoId; name: string; description?: string }
export interface EnvInfo extends Sourced {
  id: string; name: string; actions: string[]; observationLabels?: string[]; framesAvailable?: boolean;
}

export type ModelStatus = 'available' | 'missing' | 'incompatible';
export type ExpCategory = 'pilot' | 'ablation' | 'benchmark';
export interface ModelStats {
  classicalParams?: number; quantumParams?: number; sizeBytes?: number;
  inferenceMs?: number; trainMsPerStep?: number; memoryMB?: number;
}
export interface ModelRecord extends Sourced {
  id: string; name: string; algorithm: AlgoId; environment: string;
  steps?: number; episodes?: number; seed?: number; createdAt?: string;
  evalMean?: number; evalStd?: number; evalEpisodes?: number;
  sizeBytes?: number; path?: string; status: ModelStatus;
  experimentCategory?: ExpCategory; experimentId?: string;
  config?: Record<string, unknown>; stats?: ModelStats;
  /** Where the model came from: PRETRAINED | SAVED EXPERIMENT | LIVE TRAINING (never presented without one). */
  provenance?: string; label?: string; attempt?: number; selection?: string; statusNote?: string; runStatus?: string | null; resumable?: boolean; resumeNote?: string;
}
export interface CheckpointRecord extends Sourced {
  id: string; modelId: string; step?: number; path: string; sizeBytes?: number; status: ModelStatus;
}
export interface CurvePoint { step: number; reward: number }
export interface CompareRun extends Sourced {
  runId: string; modelId?: string; algorithm: AlgoId; environment: string; seed: number;
  experimentId?: string; curve: CurvePoint[]; evalRewards: number[]; evalEpisodes: number;
  finalEval?: number; best?: number; trainTimeSec?: number; stats?: ModelStats;
}
export interface Artifact { name: string; path: string }
export interface ExperimentRecord extends Sourced {
  id: string; name: string; category: ExpCategory; date?: string; status: string;
  algorithms: AlgoId[]; environments: string[]; seeds: number[];
  config?: Record<string, unknown>; hardware?: Record<string, string>;
  changedFactor?: string; // ablations
  runIds?: string[]; checkpoints?: string[]; artifacts?: Artifact[];
  finalResults?: { algorithm: AlgoId; environment: string; mean: number; std: number | null; seeds: number; evalEpisodes: number; factorValue?: string; successRate?: number; lowSeedCount?: boolean }[];
  notes?: string;
}

export interface ConfigField {
  key: string; label: string; type: 'number' | 'integer' | 'boolean' | 'select' | 'string';
  default?: unknown; min?: number; max?: number; step?: number; options?: string[]; group?: string; help?: string;
}
export interface ConfigSchema extends Sourced { algorithm: AlgoId; fields: ConfigField[] }
export interface TrainStartRequest {
  algorithm: AlgoId; environment: string; config: Record<string, unknown>;
  resumeFromModelId?: string; resumeFromCheckpointId?: string;
}
export type TrainStatus = 'starting' | 'running' | 'paused' | 'stopped' | 'completed' | 'failed';
export interface TrainingEvent extends Sourced {
  runId: string; status: TrainStatus; step: number; totalSteps?: number; episode?: number;
  episodeReward?: number; movingAvg?: number; loss?: number; epsilon?: number; meanQ?: number;
  tdError?: number; gradNorm?: number; stepsPerSec?: number; bufferFill?: number; evalReward?: number;
  elapsedSec?: number; etaSec?: number; log?: string[];
}

export interface WatchRequest {
  algorithm: AlgoId; environment: string; modelId?: string; seed: number; greedy: boolean;
}
export interface WatchStep extends Sourced {
  sessionId: string; episode: number; step: number; observation: number[];
  action?: number; actionName?: string; qValues?: number[]; reward: number; cumulativeReward: number;
  terminated: boolean; truncated: boolean; terminationReason?: string;
  frame?: string; // base64 image (jpeg/png) or data: URL
  episodeLength?: number;
  /** Provenance of the model being watched (UNTRAINED = random weights, NOT a trained result). */
  modelBadge?: string; modelLabel?: string; modelId?: string; explored?: boolean;
}
export type WatchAction = 'play' | 'pause' | 'step' | 'reset' | 'record/start' | 'record/stop';
export interface Recording extends Sourced { id: string; sessionId?: string; createdAt?: string; path: string; environment?: string; algorithm?: AlgoId; url?: string; sizeBytes?: number; modelBadge?: string; format?: string; frames?: number }

// ---- Quantum inspection ----
export interface CircuitGate { name: string; targets: number[]; controls?: number[]; param?: string; value?: number }
export interface CircuitLayer { name: string; gates: CircuitGate[] }
export interface CircuitDesc extends Sourced {
  modelId?: string; nQubits: number; layers: CircuitLayer[]; measuredQubits?: number[];
  provenance?: string; ansatz?: string; embedding?: string; differentiation?: string; trainableWeights?: boolean; note?: string; dueling?: boolean;
  measurement?: string; parameters?: { name: string; value: number; trainable: boolean }[];
  execution?: string; // e.g. "classical state-vector simulation"
}
// `observation` = the vector the NETWORK receives; `rawObservation` = the environment's own values (physical units where the environment is scaled for the network). Send one of them.
export interface ForwardRequest { modelId: string; observation?: number[]; rawObservation?: number[]; shots?: number }
export interface VectorStage { values: number[]; labels?: string[]; note?: string }
export interface ScalingInfo { applied: boolean; kind: string; note: string }
/** Stage 1: the ENVIRONMENT's observation, with the labels/units the backend verified against the live environment. */
export interface RawStage extends VectorStage {
  dimension?: number; units?: string[]; kinds?: string[]; networkInput?: number[]; scaling?: ScalingInfo; representation?: string;
  labelsVerified?: boolean; envName?: string; envSlug?: string; derived?: { agentCell: number[]; goalCell: number[]; note: string } | null;
}
export interface ForwardArchitecture {
  rawDim: number; networkInputDim: number; scaling: string; encoderHidden: number[]; encoderOutDim: number; nQubits: number; nMeasurements: number;
  decoderHidden: number[]; nActions: number; actionLabels: string[];
}
export interface ObservationFeature {
  index: number; name: string; unit: string; kind: 'continuous' | 'binary'; description: string; networkLo: number; networkHi: number; rawLo: number | null; rawHi: number | null;
}
export interface ObservationInfo extends Sourced {
  modelId: string; provenance: string; envSlug: string; envName: string; dimension: number; modelInputDim: number; matchesModel: boolean; labelsVerified: boolean;
  representation: string; features: ObservationFeature[]; actions: string[]; scaling: ScalingInfo;
  maze?: { rows: number; cols: number; walls: number[][]; start: number[]; goal: number[] };
  sample: { seed: number; networkInput: number[]; raw: number[]; derived: { agentCell: number[]; goalCell: number[]; note: string } | null; note: string };
}
export interface ForwardResult extends Sourced {
  modelId: string; execution: string; // honest description, e.g. "classical state-vector simulation (PennyLane default.qubit)"
  stages: {
    raw: RawStage; preprocessed?: VectorStage; encoded?: VectorStage;
    measurement: { expectations?: number[]; probabilities?: number[]; basisLabels?: string[]; shots?: number | null; exact: boolean; note?: string };
    decoded?: VectorStage;
    qValues: VectorStage & { selectedAction?: number };
  };
  architecture?: ForwardArchitecture; // actual dimensions of every stage (read from the model), so nothing is assumed
  baselineQValues?: VectorStage; // from an actual classical counterpart, only if available
}

export interface StreamHandlers<T> { onMessage: (m: T) => void; onStatus: (s: StreamStatus) => void }

export interface Api {
  kind: 'http' | 'mock';
  health(): Promise<Health>;
  algorithms(): Promise<ListResponse<AlgorithmInfo>>;
  environments(): Promise<ListResponse<EnvInfo>>;
  models(): Promise<ListResponse<ModelRecord>>;
  activeModel(): Promise<Sourced & { modelId: string | null }>;
  loadModel(id: string): Promise<Sourced & { modelId: string }>;
  checkpoints(modelId: string): Promise<ListResponse<CheckpointRecord>>;
  experiments(category?: ExpCategory): Promise<ListResponse<ExperimentRecord>>;
  experimentMetrics(id: string): Promise<ListResponse<CompareRun>>;
  configSchema(algorithm: AlgoId, environment?: string): Promise<ConfigSchema>;
  startTraining(req: TrainStartRequest): Promise<Sourced & { runId: string }>;
  trainingControl(runId: string, action: 'pause' | 'resume' | 'stop'): Promise<Sourced>;
  trainingStatus(runId: string): Promise<TrainingEvent>;
  subscribeTraining(runId: string, h: StreamHandlers<TrainingEvent>): () => void;
  createWatch(req: WatchRequest): Promise<Sourced & { sessionId: string; modelBadge?: string; modelLabel?: string; modelId?: string }>;
  watchControl(sessionId: string, action: WatchAction, body?: Record<string, unknown>): Promise<Sourced>;
  subscribeWatch(sessionId: string, h: StreamHandlers<WatchStep>): () => void;
  recordings(): Promise<ListResponse<Recording>>;
  compare(environment: string, runIds?: string[]): Promise<ListResponse<CompareRun>>;
  forward(req: ForwardRequest): Promise<ForwardResult>;
  circuit(modelId: string): Promise<CircuitDesc>;
}
