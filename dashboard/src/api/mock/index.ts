// ALL synthetic data lives in this folder. Delete src/api/mock/ and the import in src/api/index.ts to remove it.
// Nothing here represents real research results: every payload is tagged source:'synthetic'.
import type {
  Api, AlgoId, CircuitDesc, CompareRun, ConfigField, ExperimentRecord, ForwardResult, ModelRecord,
  StreamHandlers, TrainingEvent, WatchStep, TrainStatus,
} from '../types';
import { ALGORITHMS, ALGO_IDS, ENVIRONMENTS } from '../../config/registry';
import { mean, std } from '../../lib';

const S = 'synthetic' as const;
const delay = <T,>(v: T, ms = 150) => new Promise<T>((r) => setTimeout(() => r(v), ms));
function rng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Reward scales per env; every algorithm draws its plateau from the SAME random range (no built-in "winner").
const SCALE: Record<string, [number, number, number, number]> = {
  'CartPole-v1': [20, 150, 500, 20], 'MountainCar-v0': [-200, -170, -110, 20],
};
const DEMO_ENVS = Object.keys(SCALE);
const SEEDS = [0, 1, 2];

const RUNS: Record<string, CompareRun> = {};
const MODELS: ModelRecord[] = [];
let idx = 0;
for (const env of DEMO_ENVS) for (const algo of ALGO_IDS) for (const seed of SEEDS) {
  idx++;
  const id = `demo-run-${String(idx).padStart(2, '0')}`;
  const r = rng(idx * 7919 + seed);
  const [lo, hiMin, hiMax, tau0] = SCALE[env];
  const hi = hiMin + r() * (hiMax - hiMin);
  const tau = (tau0 + r() * 15) * 1000 / 20;
  const curve = Array.from({ length: 40 }, (_, i) => {
    const step = i * 1250;
    const base = lo + (hi - lo) * (1 - Math.exp(-step / (tau * 10)));
    return { step, reward: base + (r() - 0.5) * (hi - lo) * 0.18 };
  });
  const last = curve[curve.length - 1].reward;
  const evalRewards = Array.from({ length: 10 }, () => last + (r() - 0.5) * (hi - lo) * 0.1);
  const stats = {
    classicalParams: 17000 + Math.round(r() * 5000), quantumParams: algo === 'hqdqn' ? 24 : undefined,
    sizeBytes: 90000 + Math.round(r() * 40000), inferenceMs: +(0.3 + r() * (algo === 'hqdqn' ? 6 : 0.5)).toFixed(2),
    trainMsPerStep: +(1 + r() * 3).toFixed(2), memoryMB: Math.round(200 + r() * 150),
  };
  RUNS[id] = {
    source: S, runId: id, modelId: id, algorithm: algo, environment: env, seed, curve, evalRewards,
    evalEpisodes: 10, finalEval: mean(evalRewards), best: Math.max(...curve.map((c) => c.reward)),
    trainTimeSec: 600 + Math.round(r() * 900), stats,
  };
  MODELS.push({
    source: S, id, name: id, algorithm: algo, environment: env, steps: 50000, episodes: 400 + Math.round(r() * 200), seed,
    createdAt: '2000-01-01T00:00:00Z', evalMean: mean(evalRewards), evalStd: std(evalRewards), evalEpisodes: 10,
    sizeBytes: stats.sizeBytes, path: `demo://checkpoints/${id}.pt`,
    status: idx === 5 ? 'missing' : idx === 9 ? 'incompatible' : 'available',
    experimentCategory: (['pilot', 'ablation', 'benchmark'] as const)[idx % 3],
    config: { learning_rate: 1e-3, gamma: 0.99, batch_size: 64, note: 'synthetic demo config' }, stats,
  });
}

const EXPERIMENTS: ExperimentRecord[] = (['pilot', 'ablation', 'benchmark'] as const).map((c, i) => ({
  source: S, id: `demo-exp-${c}-01`, name: `demo-exp-${c}-01`, category: c, date: '2000-01-01', status: 'synthetic',
  algorithms: ALGO_IDS, environments: DEMO_ENVS, seeds: SEEDS,
  config: { learning_rate: c === 'ablation' ? 5e-4 * (i + 1) : 1e-3, gamma: 0.99, n_qubits: c === 'ablation' ? 4 : 'n/a', total_steps: 50000 },
  hardware: { cpu: 'synthetic', gpu: 'synthetic', python: 'n/a' },
  changedFactor: c === 'ablation' ? 'learning_rate (synthetic example)' : undefined,
  runIds: MODELS.filter((m) => m.experimentCategory === c).map((m) => m.id),
  checkpoints: MODELS.filter((m) => m.experimentCategory === c).map((m) => m.id),
  artifacts: [{ name: 'demo-log.txt', path: 'demo://logs/demo-log.txt' }],
  finalResults: DEMO_ENVS.flatMap((env) => ALGO_IDS.map((a) => {
    const rs = Object.values(RUNS).filter((r) => r.algorithm === a && r.environment === env && MODELS.find((m) => m.id === r.runId)?.experimentCategory === c);
    const f = rs.map((r) => r.finalEval ?? 0);
    return { algorithm: a, environment: env, mean: mean(f), std: std(f), seeds: rs.length, evalEpisodes: 10, factorValue: c === 'ablation' ? `lr=${5e-4 * (i + 1)}` : undefined };
  })).filter((r) => r.seeds > 0),
  notes: 'Synthetic demo experiment. Not a real result.',
}));

let active: string | null = null;

// ---- Training simulation ----
const TRAIN = new Map<string, { status: TrainStatus; step: number; total: number; timer?: number; handlers: Set<StreamHandlers<TrainingEvent>>; r: () => number; t0: number; last?: TrainingEvent }>();
let trainCount = 0;
function trainTick(id: string) {
  const t = TRAIN.get(id)!;
  if (t.status !== 'running') return;
  t.step = Math.min(t.total, t.step + Math.round(t.total / 80));
  const p = t.step / t.total;
  const done = t.step >= t.total;
  if (done) t.status = 'completed';
  const ev: TrainingEvent = {
    source: S, runId: id, status: t.status, step: t.step, totalSteps: t.total, episode: Math.round(t.step / 120),
    episodeReward: 20 + p * 150 + (t.r() - 0.5) * 40, loss: 1 / (1 + p * 8) + t.r() * 0.05, epsilon: Math.max(0.05, 1 - p * 1.2),
    meanQ: p * 30 + t.r() * 2, tdError: 0.5 / (1 + p * 5), stepsPerSec: 800 + t.r() * 100, bufferFill: Math.min(1, p * 3),
    evalReward: p > 0.1 ? 20 + p * 140 + (t.r() - 0.5) * 20 : undefined, elapsedSec: (Date.now() - t.t0) / 1000,
    etaSec: (1 - p) * 30, log: [`[synthetic] step ${t.step}/${t.total}`],
  };
  t.last = ev;
  t.handlers.forEach((h) => h.onMessage(ev));
  if (done) window.clearInterval(t.timer);
}

// ---- Watch simulation ----
interface Sess { env: string; algo: AlgoId; seed: number; speed: number; episode: number; step: number; cum: number; timer?: number; handlers: Set<StreamHandlers<WatchStep>>; r: () => number; last?: WatchStep }
const SESS = new Map<string, Sess>();
let sessCount = 0;
function watchStep(id: string): WatchStep {
  const s = SESS.get(id)!;
  s.step++;
  const def = ENVIRONMENTS.find((e) => e.id === s.env) ?? ENVIRONMENTS[0];
  const t = s.step / 10 + s.seed + s.episode;
  let obs: number[];
  if (s.env === 'CartPole-v1') obs = [Math.sin(t / 3) * 0.8, Math.cos(t / 3) * 0.3, Math.sin(t) * 0.12, Math.cos(t) * 0.4];
  else if (s.env === 'MountainCar-v0') obs = [-0.5 + Math.sin(t / 4) * 0.6, Math.cos(t / 4) * 0.04];
  else obs = def.obs.map((_, i) => Math.sin(t + i));
  const q = def.actions.map(() => s.r() * 2 - 1);
  const a = q.indexOf(Math.max(...q));
  const reward = s.env === 'MountainCar-v0' ? -1 : 1;
  s.cum += reward;
  const truncated = s.step >= 120;
  const msg: WatchStep = {
    source: S, sessionId: id, episode: s.episode, step: s.step, observation: obs, action: a, actionName: def.actions[a],
    qValues: q, reward, cumulativeReward: s.cum, terminated: false, truncated, terminationReason: truncated ? 'synthetic time limit' : undefined,
    episodeLength: s.step,
  };
  if (truncated) { s.episode++; s.step = 0; s.cum = 0; }
  s.last = msg;
  s.handlers.forEach((h) => h.onMessage(msg));
  return msg;
}

// ---- Circuit / forward (synthetic 4-qubit circuit; NOT a depiction of the real implementation) ----
const NQ = 4;
function circuitDesc(modelId: string): CircuitDesc {
  const params: CircuitDesc['parameters'] = [];
  const layers: CircuitDesc['layers'] = [{ name: 'Input encoding', gates: Array.from({ length: NQ }, (_, q) => ({ name: 'RY', targets: [q], param: `x[${q}]` })) }];
  for (let l = 0; l < 2; l++) {
    const gates = [];
    for (let q = 0; q < NQ; q++) { params.push({ name: `θ${l}_${q}`, value: Math.sin(l * 5 + q), trainable: true }); gates.push({ name: 'RY', targets: [q], param: `θ${l}_${q}` }); }
    for (let q = 0; q < NQ - 1; q++) gates.push({ name: 'CNOT', targets: [q + 1], controls: [q] });
    layers.push({ name: `Variational layer ${l + 1}`, gates });
  }
  return { source: S, modelId, nQubits: NQ, layers, measuredQubits: [0, 1, 2, 3], measurement: 'Pauli-Z expectation per qubit', parameters: params, execution: 'SYNTHETIC DEMO circuit (not the real implementation)' };
}
function forward(modelId: string, obs: number[], shots?: number): ForwardResult {
  const pre = obs.map((x) => Math.tanh(x));
  const ang = Array.from({ length: NQ }, (_, i) => Math.PI * (pre[i % pre.length] ?? 0));
  const ez = ang.map((a, i) => Math.cos(a) * Math.cos(Math.sin(i + 1)));
  const p1 = ez.map((e) => (1 - e) / 2);
  const probs = Array.from({ length: 2 ** NQ }, (_, k) => p1.reduce((acc, p, q) => acc * (((k >> (NQ - 1 - q)) & 1) ? p : 1 - p), 1));
  const q = [ez[0] + ez[1] * 0.5, ez[2] - ez[3] * 0.5, ez[1] + ez[3] * 0.3].slice(0, 3);
  return {
    source: S, modelId, execution: 'SYNTHETIC DEMO values — not computed by any circuit',
    stages: {
      raw: { values: obs }, preprocessed: { values: pre, note: 'tanh scaling (synthetic)' }, encoded: { values: ang, note: 'rotation angles (rad)' },
      measurement: { expectations: ez, probabilities: probs, basisLabels: probs.map((_, k) => k.toString(2).padStart(NQ, '0')), shots: shots ?? null, exact: !shots },
      decoded: { values: q }, qValues: { values: q, selectedAction: q.indexOf(Math.max(...q)) },
    },
  };
}

function schema(algorithm: AlgoId): ConfigField[] {
  const f: ConfigField[] = [
    { key: 'total_steps', label: 'Training steps', type: 'integer', default: 20000, min: 1000, group: 'Training' },
    { key: 'learning_rate', label: 'Learning rate', type: 'number', default: 0.001, step: 0.0001, group: 'Optimisation' },
    { key: 'gamma', label: 'Discount factor', type: 'number', default: 0.99, min: 0, max: 1, step: 0.001, group: 'Optimisation' },
    { key: 'batch_size', label: 'Batch size', type: 'integer', default: 64, group: 'Optimisation' },
    { key: 'buffer_size', label: 'Replay buffer size', type: 'integer', default: 50000, group: 'Replay' },
    { key: 'eps_start', label: 'Epsilon start', type: 'number', default: 1, step: 0.05, group: 'Exploration' },
    { key: 'eps_end', label: 'Epsilon end', type: 'number', default: 0.05, step: 0.01, group: 'Exploration' },
    { key: 'eps_decay_steps', label: 'Epsilon decay steps', type: 'integer', default: 10000, group: 'Exploration' },
    { key: 'eval_freq', label: 'Evaluation frequency (steps)', type: 'integer', default: 2000, group: 'Evaluation' },
    { key: 'eval_episodes', label: 'Evaluation episodes', type: 'integer', default: 10, group: 'Evaluation' },
    { key: 'seed', label: 'Seed', type: 'integer', default: 0, group: 'Training' },
    { key: 'checkpoint_freq', label: 'Checkpoint frequency (steps)', type: 'integer', default: 5000, group: 'Training' },
  ];
  if (algorithm === 'rainbow') f.push(
    { key: 'dueling', label: 'Dueling', type: 'boolean', default: true, group: 'Rainbow components' },
    { key: 'prioritized_replay', label: 'Prioritized replay', type: 'boolean', default: true, group: 'Rainbow components' },
    { key: 'noisy', label: 'Noisy networks (NoisyNet-only ablation)', type: 'boolean', default: false, group: 'Rainbow components' },
    { key: 'n_step', label: 'n-step returns', type: 'integer', default: 3, group: 'Rainbow components' },
    { key: 'distributional', label: 'Distributional (C51)', type: 'boolean', default: true, group: 'Rainbow components' });
  if (algorithm === 'hqdqn') f.push(
    { key: 'n_qubits', label: 'Qubits', type: 'integer', default: 4, group: 'Quantum' },
    { key: 'n_layers', label: 'Circuit layers', type: 'integer', default: 2, group: 'Quantum' });
  return f;
}

export const mockApi: Api = {
  kind: 'mock',
  health: () => delay({ source: S, status: 'ok', version: 'synthetic-demo', cpu: 'Synthetic CPU', gpu: 'Synthetic GPU', renderingAvailable: true, quantumAvailable: true, activeTrainingRunId: active }),
  algorithms: () => delay({ source: S, items: ALGO_IDS.map((id) => ({ source: S, id, name: ALGORITHMS[id].name, description: ALGORITHMS[id].blurb })) }),
  environments: () => delay({ source: S, items: ENVIRONMENTS.map((e) => ({ source: S, id: e.id, name: e.name, actions: e.actions, observationLabels: e.obs, framesAvailable: false })) }),
  models: () => delay({ source: S, items: MODELS }),
  activeModel: () => delay({ source: S, modelId: null }),
  loadModel: (id) => delay({ source: S, modelId: id }, 400),
  checkpoints: (modelId) => delay({ source: S, items: [10000, 30000, 50000].map((step) => ({ source: S, id: `${modelId}-ckpt-${step}`, modelId, step, path: `demo://checkpoints/${modelId}-${step}.pt`, sizeBytes: 100000, status: 'available' as const })) }),
  experiments: (c) => delay({ source: S, items: c ? EXPERIMENTS.filter((e) => e.category === c) : EXPERIMENTS }),
  experimentMetrics: (id) => delay({ source: S, items: (EXPERIMENTS.find((e) => e.id === id)?.runIds ?? []).map((r) => RUNS[r]) }),
  configSchema: (a) => delay({ source: S, algorithm: a, fields: schema(a) }),
  startTraining: async () => {
    const id = `demo-train-${String(++trainCount).padStart(2, '0')}`;
    const t = { status: 'running' as TrainStatus, step: 0, total: 20000, handlers: new Set<StreamHandlers<TrainingEvent>>(), r: rng(trainCount), t0: Date.now(), timer: 0 };
    t.timer = window.setInterval(() => trainTick(id), 500);
    TRAIN.set(id, t); active = id;
    return delay({ source: S, runId: id });
  },
  trainingControl: async (id, a) => {
    const t = TRAIN.get(id);
    if (t) { t.status = a === 'pause' ? 'paused' : a === 'resume' ? 'running' : 'stopped'; if (a === 'stop') window.clearInterval(t.timer); t.handlers.forEach((h) => t.last && h.onMessage({ ...t.last, status: t.status })); }
    if (a === 'stop' && active === id) active = null;
    return delay({ source: S });
  },
  trainingStatus: async (id) => delay(TRAIN.get(id)?.last ?? { source: S, runId: id, status: 'starting', step: 0 }),
  subscribeTraining: (id, h) => {
    const t = TRAIN.get(id);
    t?.handlers.add(h); h.onStatus('open');
    return () => { t?.handlers.delete(h); };
  },
  createWatch: async (req) => {
    const id = `demo-session-${++sessCount}`;
    SESS.set(id, { env: req.environment, algo: req.algorithm, seed: req.seed, speed: 1, episode: 1, step: 0, cum: 0, handlers: new Set(), r: rng(req.seed + 1) });
    return delay({ source: S, sessionId: id });
  },
  watchControl: async (id, action, body) => {
    const s = SESS.get(id); if (!s) return { source: S };
    window.clearInterval(s.timer);
    if (action === 'play') { s.speed = Number(body?.speed ?? 1); s.timer = window.setInterval(() => watchStep(id), 400 / s.speed); }
    else if (action === 'step') watchStep(id);
    else if (action === 'reset') { s.episode = 1; s.step = 0; s.cum = 0; watchStep(id); }
    return { source: S };
  },
  subscribeWatch: (id, h) => {
    const s = SESS.get(id); s?.handlers.add(h); h.onStatus('open');
    return () => { s?.handlers.delete(h); if (s && s.handlers.size === 0) window.clearInterval(s.timer); };
  },
  recordings: () => delay({ source: S, items: [] }),
  compare: (env, ids) => delay({ source: S, items: Object.values(RUNS).filter((r) => r.environment === env && (!ids?.length || ids.includes(r.runId))) }),
  forward: (r) => delay(forward(r.modelId, r.observation ?? r.rawObservation ?? [], r.shots), 250),
  circuit: (id) => delay(circuitDesc(id)),
};
