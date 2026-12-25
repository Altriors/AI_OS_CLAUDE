import type { ConnStatus, RunStatus } from '../api/monitor';
import { STATUS_FILL, STATUS_STYLE } from '../api/monitor';

export function StatusBadge({ status, title }: { status: RunStatus; title?: string }) {
  return <span title={title} className={`pill ${STATUS_STYLE[status]} ${status === 'running' ? 'animate-pulse' : ''}`}>{status}</span>;
}

/** PILOT results are historical; FORMAL results are the primary evidence. Never mix the two visually. */
export function KindBadge({ kind }: { kind: string | null }) {
  const formal = kind === 'formal';
  return (
    <span title={formal ? 'Formal benchmark run (seeds 0-4, primary evidence)' : kind === 'pilot' ? 'Pilot run (short budget, not evidence for conclusions)' : 'Other run'}
      className={`pill ${formal ? 'bg-indigo-50 text-indigo-700 border-indigo-400' : kind === 'pilot' ? 'bg-slate-100 text-slate-700 border-slate-400' : 'bg-slate-50 text-slate-500 border-slate-300'}`}>
      {(kind ?? 'unknown').toUpperCase()}
    </span>
  );
}

export function ProgressBar({ pct, status }: { pct: number | null; status?: RunStatus }) {
  const v = pct === null ? 0 : Math.max(0, Math.min(100, pct));
  return (
    <div className="w-full bg-slate-100 rounded h-2 overflow-hidden" role="progressbar" aria-valuenow={v} aria-valuemin={0} aria-valuemax={100} title={pct === null ? 'progress unknown' : `${v.toFixed(1)}%`}>
      <div className="h-2" style={{ width: `${v}%`, background: STATUS_FILL[status ?? 'running'] }} />
    </div>
  );
}

const CONN: Record<ConnStatus, { label: string; cls: string }> = {
  live: { label: 'Live stream connected', cls: 'bg-emerald-50 text-emerald-700 border-emerald-300' },
  connecting: { label: 'Connecting…', cls: 'bg-slate-100 text-slate-600 border-slate-300' },
  polling: { label: 'Polling every 2 s (stream unavailable)', cls: 'bg-sky-50 text-sky-700 border-sky-300' },
  lost: { label: 'Connection lost: retrying (training is unaffected)', cls: 'bg-red-50 text-red-700 border-red-300' },
};
export const ConnPill = ({ conn }: { conn: ConnStatus }) => <span className={`pill ${CONN[conn].cls}`}>{CONN[conn].label}</span>;

export function StatusSegments({ row }: { row: { total: number } & Record<RunStatus, number> }) {
  const order: RunStatus[] = ['completed', 'running', 'interrupted', 'failed', 'unknown', 'queued'];
  return (
    <div className="flex h-3 w-full rounded overflow-hidden bg-slate-100" title={order.map((s) => `${s}: ${row[s]}`).join(' · ')}>
      {order.map((s) => (row[s] ? <div key={s} style={{ width: `${(100 * row[s]) / row.total}%`, background: STATUS_FILL[s] }} /> : null))}
    </div>
  );
}
