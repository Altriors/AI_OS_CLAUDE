// Observation description for the Quantum Inspector (GET /api/inspect/observation). Real backend only: in Demo Data mode the page builds its
// description from the static environment registry instead and says so. The shapes are declared in api/types.ts (ObservationInfo).
import { BASE } from './http';
import type { ObservationInfo } from './types';

export async function fetchObservationInfo(modelId: string, seed = 0): Promise<ObservationInfo> {
  const ctl = new AbortController();
  const t = setTimeout(() => ctl.abort(), 15000);
  try {
    const r = await fetch(`${BASE}/api/inspect/observation?model_id=${encodeURIComponent(modelId)}&seed=${seed}`, { signal: ctl.signal });
    const body = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(`GET /api/inspect/observation -> HTTP ${r.status}: ${(body as { error?: string }).error ?? 'no explanation'}`);
    return body as ObservationInfo;
  } finally { clearTimeout(t); }
}
