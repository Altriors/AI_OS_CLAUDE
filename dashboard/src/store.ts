import { create } from 'zustand';
import { persist } from 'zustand/middleware';
import type { TrainingEvent, AlgoId } from './api/types';

export interface Preset { name: string; algorithm: string; environment: string; values: Record<string, unknown> }
export interface TrainRun { id: string; algorithm: string; environment: string; events: TrainingEvent[]; status: string; stream: string; log: string[] }

interface AppState {
  // persisted preferences
  demo: boolean; presentation: boolean; smoothing: number; presets: Preset[];
  setDemo: (v: boolean) => void; setPresentation: (v: boolean) => void; setSmoothing: (n: number) => void;
  savePreset: (p: Preset) => void; deletePreset: (name: string) => void;
  // cross-page selections (session only)
  loadedModelId: string | null; setLoadedModel: (id: string | null) => void;
  watchSel: { algorithm?: AlgoId; environment: string; modelId?: string; seed: number };
  setWatchSel: (p: Partial<AppState['watchSel']>) => void;
  quantumObs: number[] | null; quantumModelId: string | null;
  sendToQuantum: (obs: number[] | null, modelId?: string | null) => void;
  compareSel: { environment: string; runIds: string[] };
  setCompareSel: (p: Partial<AppState['compareSel']>) => void;
  resumeFrom: { modelId: string } | null; setResumeFrom: (v: { modelId: string } | null) => void;
  // training runs (kept globally so status is visible on every page)
  runs: Record<string, TrainRun>; activeRunId: string | null;
  addRun: (r: TrainRun) => void; pushTraining: (id: string, e: TrainingEvent) => void; setRunStream: (id: string, s: string) => void;
  setRunStatus: (id: string, s: string) => void; setActiveRun: (id: string | null) => void;
}

export const useApp = create<AppState>()(
  persist(
    (set) => ({
      demo: false, presentation: false, smoothing: 1, presets: [],
      setDemo: (demo) => set({ demo }),
      setPresentation: (presentation) => set({ presentation }),
      setSmoothing: (smoothing) => set({ smoothing }),
      savePreset: (p) => set((s) => ({ presets: [...s.presets.filter((x) => x.name !== p.name), p] })),
      deletePreset: (name) => set((s) => ({ presets: s.presets.filter((x) => x.name !== name) })),
      loadedModelId: null, setLoadedModel: (loadedModelId) => set({ loadedModelId }),
      watchSel: { environment: 'CartPole-v1', seed: 0 },
      setWatchSel: (p) => set((s) => ({ watchSel: { ...s.watchSel, ...p } })),
      quantumObs: null, quantumModelId: null,
      sendToQuantum: (quantumObs, modelId) => set((s) => ({ quantumObs, quantumModelId: modelId ?? s.quantumModelId })),
      compareSel: { environment: 'CartPole-v1', runIds: [] },
      setCompareSel: (p) => set((s) => ({ compareSel: { ...s.compareSel, ...p } })),
      resumeFrom: null, setResumeFrom: (resumeFrom) => set({ resumeFrom }),
      runs: {}, activeRunId: null,
      addRun: (r) => set((s) => ({ runs: { ...s.runs, [r.id]: r }, activeRunId: r.id })),
      pushTraining: (id, e) => set((s) => {
        const r = s.runs[id]; if (!r) return s;
        const events = [...r.events, e].slice(-3000);
        return { runs: { ...s.runs, [id]: { ...r, events, status: e.status, log: e.log ? [...r.log, ...e.log].slice(-500) : r.log } } };
      }),
      setRunStream: (id, stream) => set((s) => (s.runs[id] ? { runs: { ...s.runs, [id]: { ...s.runs[id], stream } } } : s)),
      setRunStatus: (id, status) => set((s) => (s.runs[id] ? { runs: { ...s.runs, [id]: { ...s.runs[id], status } } } : s)),
      setActiveRun: (activeRunId) => set({ activeRunId }),
    }),
    {
      name: 'uh-qdqn-prefs',
      partialize: (s) => ({ demo: s.demo, presentation: s.presentation, smoothing: s.smoothing, presets: s.presets }),
    },
  ),
);
