import type { Api, StreamHandlers } from './types';

// Same-origin by default (the Python server serves this UI). During `npm run dev` (port 5173) the API is expected on :8000.
export const BASE: string = (import.meta.env.VITE_API_BASE_URL as string | undefined) ??
  (typeof window !== 'undefined' && window.location.port === '5173' ? 'http://localhost:8000' : '');

async function req<T>(method: string, path: string, body?: unknown): Promise<T> {
  const ctl = new AbortController();
  const t = setTimeout(() => ctl.abort(), 8000);
  try {
    const r = await fetch(BASE + path, {
      method,
      headers: body !== undefined ? { 'Content-Type': 'application/json' } : undefined,
      body: body !== undefined ? JSON.stringify(body) : undefined,
      signal: ctl.signal,
    });
    if (!r.ok) {
      // keep the backend's own explanation (e.g. "Observation must be 8 finite numbers for Maze V2 ...") instead of a bare status code
      const detail = await r.json().then((b: { error?: string }) => b?.error, () => undefined);
      throw new Error(`${method} ${path} -> HTTP ${r.status}${detail ? `: ${detail}` : ''}`);
    }
    return (await r.json()) as T;
  } finally {
    clearTimeout(t);
  }
}

// SSE stream with automatic reconnection (native EventSource) and polling fallback after repeated failures.
function stream<T>(path: string, pollPath: string, h: StreamHandlers<T>): () => void {
  let es: EventSource | null = null;
  let poll: number | undefined;
  let errors = 0;
  const startPoll = () => {
    if (poll) return;
    h.onStatus('polling');
    poll = window.setInterval(async () => {
      try { h.onMessage(await req<T>('GET', pollPath)); h.onStatus('polling'); } catch { h.onStatus('lost'); }
    }, 1500);
  };
  if (typeof EventSource === 'undefined') startPoll();
  else {
    h.onStatus('connecting');
    es = new EventSource(BASE + path);
    es.onopen = () => { errors = 0; h.onStatus('open'); };
    es.onmessage = (e) => { try { h.onMessage(JSON.parse(e.data) as T); } catch { /* ignore malformed */ } };
    es.onerror = () => {
      errors++; h.onStatus('lost');
      if (errors >= 3 && es) { es.close(); es = null; startPoll(); }
    };
  }
  return () => { es?.close(); if (poll) window.clearInterval(poll); };
}

const q = encodeURIComponent;

export const httpApi: Api = {
  kind: 'http',
  health: () => req('GET', '/api/health'),
  algorithms: () => req('GET', '/api/algorithms'),
  environments: () => req('GET', '/api/environments'),
  models: () => req('GET', '/api/models'),
  activeModel: () => req('GET', '/api/models/active'),
  loadModel: (id) => req('POST', `/api/models/${q(id)}/load`),
  checkpoints: (id) => req('GET', `/api/checkpoints?model_id=${q(id)}`),
  experiments: (c) => req('GET', `/api/experiments${c ? `?category=${c}` : ''}`),
  experimentMetrics: (id) => req('GET', `/api/experiments/${q(id)}/metrics`),
  configSchema: (a, env) => req('GET', `/api/training/config-schema?algorithm=${q(a)}${env ? `&environment=${q(env)}` : ''}`),
  startTraining: (r) => req('POST', '/api/training/start', r),
  trainingControl: (id, a) => req('POST', `/api/training/${q(id)}/${a}`),
  trainingStatus: (id) => req('GET', `/api/training/${q(id)}/status`),
  subscribeTraining: (id, h) => stream(`/api/training/${q(id)}/stream`, `/api/training/${q(id)}/status`, h),
  createWatch: (r) => req('POST', '/api/watch/session', r),
  watchControl: (id, a, body) => req('POST', `/api/watch/${q(id)}/${a}`, body ?? {}),
  subscribeWatch: (id, h) => stream(`/api/watch/${q(id)}/stream`, `/api/watch/${q(id)}/state`, h),
  recordings: () => req('GET', '/api/recordings'),
  compare: (env, ids) => req('GET', `/api/compare?environment=${q(env)}${ids?.length ? `&run_ids=${ids.map(q).join(',')}` : ''}`),
  forward: (r) => req('POST', '/api/inspect/forward', r),
  circuit: (id) => req('GET', `/api/inspect/circuit?model_id=${q(id)}`),
};
