import type { Api } from './api/types';
import { useApp } from './store';

const unsubs = new Map<string, () => void>();

/** Subscribes to a training run's stream and keeps it in the global store (survives page navigation). */
export function trackRun(api: Api, runId: string, algorithm: string, environment: string) {
  useApp.getState().addRun({ id: runId, algorithm, environment, events: [], status: 'starting', stream: 'connecting', log: [] });
  unsubs.get(runId)?.();
  unsubs.set(runId, api.subscribeTraining(runId, {
    onMessage: (e) => useApp.getState().pushTraining(runId, e),
    onStatus: (s) => useApp.getState().setRunStream(runId, s),
  }));
}
