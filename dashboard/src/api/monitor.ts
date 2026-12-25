// Client for the READ-ONLY experiment monitor (/api/monitor/*). Real data only: there is deliberately no mock/synthetic path here,
// so nothing on the Live Monitor / Benchmark pages can ever be generated data. Missing values arrive as null and are shown as "—", never 0.
import { useEffect, useRef, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { BASE } from './http';

export type RunStatus = 'queued' | 'running' | 'completed' | 'failed' | 'interrupted' | 'unknown';
export const STATUS_ORDER: RunStatus[] = ['running', 'queued', 'completed', 'interrupted', 'failed', 'unknown'];
type N = number | null;

export interface RunSummary {
  id: string; root: string; kind: string | null; experiment: string | null; env: string | null; envName: string | null; algo: string | null;
  arm: string | null; seed: N; status: RunStatus; statusNote: string; manifestStatus: string | null; error: string | null;
  step: N; totalSteps: N; pct: N; episodes: N; elapsedS: N; runtimeS: N; epsilon: N; loss: N; lastTrainReturn: N;
  lastEvalMean: N; lastEvalSuccess: N; lastEvalStep: N; bestEvalReturn: N; updatedAt: string | null; progressAgeS: N; resumable: boolean;
  checkpoints: Record<string, boolean>; configHash: string | null; canonical: boolean | null;
}
export interface EvalPoint { step: N; mean: N; std: N; success: N; length: N; episodes: N }
export interface TrainPoint { step: N; loss: N; epsilon: N; meanQ: N; gradNorm: N; stepsPerS: N; beta: N }
export interface EpisodePoint { episode: N; step: N; return: N; length: N; success: N; epsilon: N }
export interface FinalBlock { meanReturn: N; stdReturn: N; successRate: N; episodes: number; meanLength: N }
export interface RunDetail {
  source: 'live' | 'recorded'; run: RunSummary;
  config: { algo: string | null; network: string | null; learningRate: N; learningRateNote: string; gamma: N; batchSize: number | null; totalSteps: number | null; evalInterval: number | null; evalEpisodes: number | null; checkpointInterval: number | null };
  manifest: { configHash: string | null; canonical: boolean | null; nParameters: number | null; gradientUpdates: number | null; runtimeSeconds: Record<string, number> | null; resumeSteps: number[] | null; createdAt: string | null; finishedAt: string | null };
  series: { eval: EvalPoint[]; train: TrainPoint[]; episodes: EpisodePoint[]; labels: { eval: string; episodes: string; train: string } };
  finalEval: { last: FinalBlock | null; best: FinalBlock | null; primary: string | null; note: string } | null;
  checkpoints: { name: string; sizeBytes: number; modified: string; role: string }[];
  integrity: { verified: boolean; problems: string[] } | null;
}
export interface MatrixCell {
  env: string; algo: string; arm: string | null; label: string; seed: number; plannedSteps: number; evalInterval: number; evalEpisodes: number; expectedPath: string;
  status: RunStatus; statusNote: string; runId: string | null; step: N; pct: N; runtimeS: N; elapsedS: N; checkpoints: Record<string, boolean> | null;
  resumable: boolean; lastEvalMean: N; lastEvalSuccess: N; configMatchesPlan: boolean | null;
}
export type GroupRow = { key: string | number; total: number; pct: number } & Record<RunStatus, number>;
export interface Matrix {
  source: string; plan: { id: string; kind: string; name: string; file: string }; total: number; counts: Record<RunStatus, number>; pct: number; cells: MatrixCell[];
  byAlgorithm: GroupRow[]; byEnvironment: GroupRow[]; bySeed: GroupRow[]; unexpected: { runId: string; algo: string | null; env: string | null; seed: N; status: RunStatus }[];
  estimate: { remainingSeconds: N; complete: boolean; missingReference: string[]; note: string };
}
export interface Plan { id: string; file: string; kind: string; name: string; nRuns: number; seeds: number[] }
export interface ResultRun { env: string; algo: string; seed: number; finalMean: N; finalStd: N; finalSuccess: N; finalEpisodes: number; bestCheckpointMean: N; runtimeS: N; trainRuntimeS: N; inferenceMs: N; parameters: number | null; envSteps: number | null; runDir: string }
export interface ResultRow { algo: string; env: string; n_seeds: number; return_mean: N; return_std: N; success_mean: N; low_n_warning?: boolean; [k: string]: unknown }
export interface Results { source: string; kind: string; name: string; runs: ResultRun[]; summary: ResultRow[]; excluded: { runDir: string; reason: string }[]; labels: Record<string, string>; note: string }
export interface CurveItem { env: string; label: string; seeds: number[]; perSeed: Record<string, { step: number; mean: number; success: N }[]>; mean: { step: number; mean: number; std: N; n: number; success: N }[] }
export interface Curves { source: string; items: CurveItem[]; note: string }

async function get<T>(path: string): Promise<T> {
  const ctl = new AbortController();
  const t = setTimeout(() => ctl.abort(), 15000);
  try {
    const r = await fetch(BASE + path, { signal: ctl.signal });
    const body = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error((body as { error?: string }).error ?? `GET ${path} -> HTTP ${r.status}`);
    return body as T;
  } finally { clearTimeout(t); }
}
const q = encodeURIComponent;
export const monitorApi = {
  runs: (kind?: string, name?: string) => get<{ items: RunSummary[] }>(`/api/monitor/runs?${kind ? `kind=${q(kind)}&` : ''}${name ? `name=${q(name)}` : ''}`),
  run: (id: string) => get<RunDetail>(`/api/monitor/runs/${q(id)}`),
  plans: () => get<{ items: Plan[] }>('/api/monitor/plans'),
  matrix: (plan: string) => get<Matrix>(`/api/monitor/matrix?plan=${q(plan)}`),
  results: (kind: string, name: string) => get<Results>(`/api/monitor/results?kind=${q(kind)}&name=${q(name)}`),
  curves: (kind: string, name: string, env?: string) => get<Curves>(`/api/monitor/curves?kind=${q(kind)}&name=${q(name)}${env ? `&env=${q(env)}` : ''}`),
};

export const usePlans = () => useQuery({ queryKey: ['mon-plans'], queryFn: monitorApi.plans, retry: false, staleTime: 30_000 });
export const useMatrix = (plan: string | null, poll = 4000) => useQuery({ queryKey: ['mon-matrix', plan], queryFn: () => monitorApi.matrix(plan as string), enabled: !!plan, refetchInterval: poll, retry: false });
export const useResults = (kind?: string, name?: string, poll = 6000) => useQuery({ queryKey: ['mon-results', kind, name], queryFn: () => monitorApi.results(kind as string, name as string), enabled: !!kind && !!name, refetchInterval: poll, retry: false });
export const useCurves = (kind?: string, name?: string, env?: string, poll = 6000) => useQuery({ queryKey: ['mon-curves', kind, name, env], queryFn: () => monitorApi.curves(kind as string, name as string, env), enabled: !!kind && !!name, refetchInterval: poll, retry: false });

/** Experiment folders use environment SLUGS (cartpole, maze_v2, ...); this shows the proper names. Unknown slugs are shown as they are. */
export const ENV_LABEL: Record<string, string> = { cartpole: 'CartPole-v1', lunarlander: 'LunarLander-v3', maze_v2: 'Maze V2', mountaincar: 'MountainCar-v0' };
export const envLabel = (slug: string | null | undefined) => (slug ? ENV_LABEL[slug] ?? slug : '—');

export type ConnStatus = 'connecting' | 'live' | 'polling' | 'lost';

/** Live push of the run list (+ the selected run's detail) over Server-Sent Events; falls back to polling after repeated failures.
 *  Reconnects automatically and re-fetches everything from the files on (re)connect, so a browser refresh never loses history. */
export function useMonitorStream(runId: string | null, kind?: string, name?: string) {
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [detail, setDetail] = useState<RunDetail | null>(null);
  const [conn, setConn] = useState<ConnStatus>('connecting');
  const [lastUpdate, setLastUpdate] = useState<number | null>(null);
  const errors = useRef(0);

  useEffect(() => {
    let es: EventSource | null = null;
    let timer: number | undefined;
    let dead = false;
    const apply = (p: { runs: RunSummary[]; detail?: RunDetail | null }) => {
      if (dead) return;
      setRuns(p.runs ?? []);
      if (runId) setDetail(p.detail ?? null); else setDetail(null);
      setLastUpdate(Date.now());
    };
    const poll = () => {
      if (timer) return;
      setConn('polling');
      const tick = async () => {
        try {
          const list = await monitorApi.runs(kind, name);
          let det: RunDetail | null = null;
          if (runId) { try { det = await monitorApi.run(runId); } catch { det = null; } }
          apply({ runs: list.items, detail: det });
          setConn('polling');
        } catch { setConn('lost'); }
      };
      void tick();
      timer = window.setInterval(tick, 2000);
    };
    if (typeof EventSource === 'undefined') poll();
    else {
      setConn('connecting');
      const params = new URLSearchParams();
      if (runId) params.set('run', runId);
      if (kind) params.set('kind', kind);
      if (name) params.set('name', name);
      es = new EventSource(`${BASE}/api/monitor/stream?${params.toString()}`);
      es.onopen = () => { errors.current = 0; setConn('live'); };
      es.onmessage = (e) => { try { apply(JSON.parse(e.data)); setConn('live'); } catch { /* ignore a malformed message */ } };
      es.onerror = () => {
        errors.current += 1; setConn('lost');
        if (errors.current >= 3 && es) { es.close(); es = null; poll(); }
      };
    }
    return () => { dead = true; es?.close(); if (timer) window.clearInterval(timer); };
  }, [runId, kind, name]);

  return { runs, detail, conn, lastUpdate };
}

// ---- formatting helpers (null-safe: a missing value is shown as an em dash, never as 0)
export const fmt = (v: N | undefined, d = 2) => (v === null || v === undefined ? '—' : v.toFixed(d));
export const fmtInt = (v: N | undefined) => (v === null || v === undefined ? '—' : Math.round(v).toLocaleString());
export const fmtPct = (v: N | undefined) => (v === null || v === undefined ? '—' : `${(v * 100).toFixed(0)}%`);
export function fmtDur(s: N | undefined): string {
  if (s === null || s === undefined) return '—';
  const x = Math.round(s); const h = Math.floor(x / 3600); const m = Math.floor((x % 3600) / 60); const sec = x % 60;
  return h ? `${h}h ${m}m` : m ? `${m}m ${sec}s` : `${sec}s`;
}
export const STATUS_STYLE: Record<RunStatus, string> = {
  running: 'bg-emerald-50 text-emerald-700 border-emerald-400', queued: 'bg-slate-100 text-slate-600 border-slate-300',
  completed: 'bg-sky-50 text-sky-700 border-sky-400', interrupted: 'bg-amber-50 text-amber-800 border-amber-400',
  failed: 'bg-red-50 text-red-700 border-red-400', unknown: 'bg-violet-50 text-violet-700 border-violet-300',
};
export const STATUS_FILL: Record<RunStatus, string> = {
  running: '#10b981', queued: '#cbd5e1', completed: '#0ea5e9', interrupted: '#f59e0b', failed: '#ef4444', unknown: '#a78bfa',
};
