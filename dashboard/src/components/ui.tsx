import type { ReactNode } from 'react';
import type { UseQueryResult } from '@tanstack/react-query';
import type { DataSource } from '../api/types';
import { algoColor, algoName } from '../config/registry';

const SRC: Record<DataSource, { label: string; cls: string; tip: string }> = {
  live: { label: 'Live', cls: 'bg-emerald-50 text-emerald-700 border-emerald-300', tip: 'Received from the connected Python backend' },
  recorded: { label: 'Recorded', cls: 'bg-sky-50 text-sky-700 border-sky-300', tip: 'Loaded from saved files, checkpoints or experiment logs' },
  placeholder: { label: 'Placeholder', cls: 'bg-slate-100 text-slate-600 border-slate-300', tip: 'No actual data available' },
  synthetic: { label: 'Synthetic Demo', cls: 'bg-amber-100 text-amber-800 border-amber-400', tip: 'Generated only to demonstrate the interface — not research data' },
};
export function DataSourceBadge({ source }: { source: DataSource }) {
  const s = SRC[source];
  return <span title={s.tip} className={`pill ${s.cls}`}>{s.label}</span>;
}

export function AlgoTag({ id }: { id: string }) {
  return (
    <span className="inline-flex items-center gap-1 text-sm font-medium">
      <span className="w-2.5 h-2.5 rounded-sm" style={{ background: algoColor(id) }} aria-hidden />
      {algoName(id)}
    </span>
  );
}

export function PageHeader({ title, sub, source, right }: { title: string; sub?: string; source?: DataSource; right?: ReactNode }) {
  return (
    <div className="flex items-start justify-between gap-3 mb-4 flex-wrap">
      <div>
        <h1 className="h1 flex items-center gap-2">{title} {source && <DataSourceBadge source={source} />}</h1>
        {sub && <p className="muted mt-0.5 max-w-3xl">{sub}</p>}
      </div>
      {right}
    </div>
  );
}

export function Empty({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="border border-dashed border-slate-300 rounded-lg p-6 text-center bg-slate-50">
      <div className="font-medium text-slate-700">{title}</div>
      {children && <div className="muted mt-1">{children}</div>}
    </div>
  );
}

export function ErrorBox({ error }: { error: unknown }) {
  const msg = (error as Error)?.message ?? '';
  // a 4xx WITH an explanation means the backend is running and rejected this request: do not tell the user to start it
  const rejected = /-> HTTP 4\d\d: /.test(msg);
  return (
    <div role="alert" className="border border-red-300 bg-red-50 rounded-lg p-4 text-sm text-red-800">
      <b>{rejected ? 'The backend rejected this request.' : 'Backend unreachable or returned an error.'}</b> {msg}
      {!rejected && <div className="mt-1 text-red-700">Start the Python backend (see README), or enable <b>Demo Data</b> in the top bar to explore the interface with synthetic data.</div>}
    </div>
  );
}

export function Async<T extends { source: DataSource }>({ q, children, isEmpty, empty }: {
  q: UseQueryResult<T>; children: (d: T) => ReactNode; isEmpty?: (d: T) => boolean; empty?: ReactNode;
}) {
  if (q.isLoading) return <div className="muted p-4" role="status">Loading…</div>;
  if (q.isError) return <ErrorBox error={q.error} />;
  if (!q.data) return null;
  if (isEmpty?.(q.data)) return <>{empty ?? <Empty title="No data available" />}</>;
  return <>{children(q.data)}</>;
}

export function Stat({ label, value, sub }: { label: string; value: ReactNode; sub?: string }) {
  return (
    <div className="border border-slate-200 rounded-md px-3 py-2 bg-white">
      <div className="text-xs text-slate-500">{label}</div>
      <div className="text-lg font-semibold tabular-nums">{value}</div>
      {sub && <div className="text-xs text-slate-500">{sub}</div>}
    </div>
  );
}

export function Field({ label, children }: { label: string; children: ReactNode }) {
  return <label className="block"><span className="label">{label}</span>{children}</label>;
}

export function SeedCaution({ n }: { n: number }) {
  if (n >= 5) return null;
  return <span className="pill bg-orange-50 text-orange-700 border-orange-300" title="Small sample: mean/std are unreliable estimates">n={n} seeds — interpret with caution</span>;
}
